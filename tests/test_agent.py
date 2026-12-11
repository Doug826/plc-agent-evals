"""Offline tests for agent variants A and B (pydantic-ai TestModel/FunctionModel).

No API keys and no real model calls. PLCWorld's public inputs are faked in a
temporary folder; the checker is a fake unless PLCWORLD_DIR is set (integration).
"""

from __future__ import annotations

import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from conftest import CANARY, SYSTEM_TEXT, USER_TEXT
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

import sim
from agent.config import AgentCaps, ModelPrice, TokenUsage, cost_usd
from agent.core import CHECK_TOOL, FINAL_CHECK_NOTE, REFUSED_NOTE, run_agent
from agent.models import FinalAnswer, RunRecord
from agent.public_inputs import PublicInputError, load_public_task

FIXTURES = Path(__file__).resolve().parent / "fixtures"
GOOD = "PROGRAM Main\nVAR\n    X10 : BOOL;\nEND_VAR\nEND_PROGRAM\n"
BROKEN = "PROGRAM Main\nVAR\n    X10 : BOOL\nEND_VAR\nEND_PROGRAM\n"
CAPS = AgentCaps(max_model_requests=6, max_repairs=2, max_output_tokens=1000, max_total_tokens=None)

_DIR = os.environ.get("PLCWORLD_DIR")
PLCWORLD = Path(_DIR).resolve() if _DIR else None
needs_plcworld = pytest.mark.skipif(
    PLCWORLD is None or not (PLCWORLD / "evaluator" / "evaluate.py").is_file(),
    reason="PLCWORLD_DIR is not set or does not hold a PLCWorld clone",
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeChecker:
    """Reports a line-3 error for any program containing 'X10 : BOOL\\n' (missing ';')."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, task_id: str, program: str) -> sim.CheckResult:
        self.calls.append(program)
        broken = "X10 : BOOL\n" in program
        issues = (
            [sim.CheckIssue(kind="local_parse_error", line=3, message="';' expected")]
            if broken
            else []
        )
        return sim.CheckResult(
            task_id=task_id,
            program_sha256=_sha(program.encode()),
            ok=not broken,
            issues=issues,
        )


def _caps(requests: int, repairs: int) -> AgentCaps:
    return AgentCaps(
        max_model_requests=requests,
        max_repairs=repairs,
        max_output_tokens=100,
        max_total_tokens=None,
    )


def _all_text(messages: list[ModelMessage]) -> str:
    chunks: list[str] = []
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, SystemPromptPart | UserPromptPart | ToolReturnPart):
                    chunks.append(str(p.content))
    return "\n".join(chunks)


def _tool_returns(messages: list[ModelMessage]) -> list[Any]:
    return [
        p.content
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.tool_name == CHECK_TOOL
    ]


def _final(info: AgentInfo, program: str) -> ModelResponse:
    args = {"program": program, "assumptions": ["a1"], "known_limits": [], "tested_conditions": []}
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


def _check(code: str) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(CHECK_TOOL, {"code": code})])


# --- public inputs and prompt -------------------------------------------------


def test_public_inputs_read_only_listed_files(fake_plcworld: Path) -> None:
    task = load_public_task("MAT-E01", fake_plcworld)
    assert task.system == SYSTEM_TEXT and task.user == USER_TEXT
    assert CANARY not in task.system + task.user


def test_public_inputs_reject_tampered_prompt(fake_plcworld: Path) -> None:
    path = fake_plcworld / "inputs/tasks/material/easy/MAT-E01/st-generation.user.md"
    path.write_text(USER_TEXT + CANARY)
    with pytest.raises(PublicInputError, match="hash mismatch"):
        load_public_task("MAT-E01", fake_plcworld)


def test_public_inputs_unknown_task(fake_plcworld: Path) -> None:
    with pytest.raises(PublicInputError, match="unknown task"):
        load_public_task("MAT-X99", fake_plcworld)


# --- variant A ----------------------------------------------------------------


def test_variant_a_returns_program_in_one_request(fake_plcworld: Path) -> None:
    seen: list[AgentInfo] = []
    sent: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info)
        sent.append(messages)
        return _final(info, GOOD)

    record, messages = run_agent(
        "A",
        "MAT-E01",
        FunctionModel(model_fn, model_name="fake-a"),
        seed=7,
        temperature=0.0,
        caps=CAPS,
        plcworld_dir=fake_plcworld,
        checker=FakeChecker(),
    )
    assert record.status == "ok"
    assert record.final is not None and record.final.program == GOOD
    assert record.final.assumptions == ["a1"] and record.final.tested_conditions == []
    assert record.turns == 1 and record.tool_calls == 0 and record.checks == []
    assert record.caps["max_model_requests"] == 1
    assert len(seen) == 1 and seen[0].function_tools == []
    settings = seen[0].model_settings or {}
    assert settings.get("seed") == 7 and settings.get("temperature") == 0.0
    assert settings.get("max_tokens") == 1000
    text = _all_text(sent[0])
    assert SYSTEM_TEXT.strip() in text and USER_TEXT.strip() in text
    assert CANARY not in _all_text(messages)
    assert CHECK_TOOL not in text


def test_variant_a_with_test_model(fake_plcworld: Path) -> None:
    model = TestModel(custom_output_args={"program": GOOD})
    record, _ = run_agent("A", "MAT-E01", model, seed=1, caps=CAPS, plcworld_dir=fake_plcworld)
    assert record.status == "ok" and record.final is not None
    assert record.final_program_sha256 == _sha(GOOD.encode())
    assert record.final_matches_passing_check is None


def test_variant_a_does_not_retry_bad_output(fake_plcworld: Path) -> None:
    calls = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"nope": 1})])

    record, _ = run_agent(
        "A", "MAT-E01", FunctionModel(model_fn), seed=1, caps=CAPS, plcworld_dir=fake_plcworld
    )
    assert calls == 1
    assert record.status in ("output_error", "cap_exceeded") and record.final is None


# --- variant B ----------------------------------------------------------------


def test_variant_b_checks_repairs_and_stops(fake_plcworld: Path) -> None:
    checker = FakeChecker()
    infos: list[AgentInfo] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        infos.append(info)
        returns = _tool_returns(messages)
        if not returns:
            return _check(BROKEN)
        if not returns[-1]["ok"]:
            return _check(GOOD)
        return _final(info, GOOD)

    record, messages = run_agent(
        "B",
        "MAT-E01",
        FunctionModel(model_fn, model_name="fake-b"),
        seed=3,
        caps=CAPS,
        plcworld_dir=fake_plcworld,
        checker=checker,
    )
    assert record.status == "ok"
    assert checker.calls == [BROKEN, GOOD, GOOD]  # two tool checks, then the final check
    assert record.final_check_calls == 1 and record.final_check_failures == 0
    assert record.final_check_passed is True
    assert [c.ok for c in record.checks] == [False, True]
    assert [c.is_repair for c in record.checks] == [False, True]
    assert record.repairs == 1 and record.tool_calls == 2 and record.turns == 3
    assert record.final_matches_passing_check is True
    assert record.model_ids == ["fake-b"]
    assert [t.name for t in infos[0].function_tools] == [CHECK_TOOL]

    first, second = _tool_returns(messages)
    assert first == {
        "ok": False,
        "errors": [{"kind": "local_parse_error", "line": 3, "message": "';' expected"}],
    }
    assert second == {"ok": True, "errors": []}
    assert CANARY not in _all_text(messages)
    system = _all_text(messages)
    assert "at most 2 times" in system and "6 model requests" in system


def test_variant_b_repair_cap_refuses_further_checks(fake_plcworld: Path) -> None:
    checker = FakeChecker()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _tool_returns(messages)
        if returns and returns[-1].get("note"):
            return _final(info, BROKEN)
        return _check(BROKEN)

    caps = AgentCaps(
        max_model_requests=10, max_repairs=1, max_output_tokens=100, max_total_tokens=None
    )
    record, messages = run_agent(
        "B", "MAT-E01", FunctionModel(model_fn), seed=1, caps=caps,
        plcworld_dir=fake_plcworld, checker=checker,
    )  # fmt: skip
    assert record.status == "ok"
    # first check + one repair; the third is refused; then the final check of the answer
    assert checker.calls == [BROKEN, BROKEN, BROKEN]
    assert [c.ran for c in record.checks] == [True, True, False]
    assert record.repairs == 1
    assert _tool_returns(messages)[-1] == {"ok": False, "errors": [], "note": REFUSED_NOTE}
    assert record.final_matches_passing_check is False
    # no repair left: the failing answer is kept, not sent back
    assert record.final_check_calls == 1 and record.final_check_failures == 1
    assert record.final_repair_turns == 0 and record.final_check_passed is False


def _retry_contents(messages: list[ModelMessage]) -> list[Any]:
    """Final-check repair turns: the output tool's return, marked as retried."""
    return [
        json.loads(str(p.content))
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.tool_name != CHECK_TOOL and p.outcome == "retried"
    ]


def test_final_check_sends_errors_back_and_accepts_fix(fake_plcworld: Path) -> None:
    checker = FakeChecker()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _final(info, GOOD if _retry_contents(messages) else BROKEN)

    record, messages = run_agent(
        "B", "MAT-E01", FunctionModel(model_fn), seed=1, caps=CAPS,
        plcworld_dir=fake_plcworld, checker=checker,
    )  # fmt: skip
    assert record.status == "ok"
    assert record.final is not None and record.final.program == GOOD
    assert checker.calls == [BROKEN, GOOD]
    assert record.turns == 2 and record.tool_calls == 0 and record.checks == []
    assert record.final_check_calls == 2 and record.final_check_failures == 1
    assert record.final_repair_turns == 1 and record.repairs == 1
    assert record.final_check_passed is True and record.final_matches_passing_check is True
    (retry,) = _retry_contents(messages)
    assert retry == {
        "ok": False,
        "errors": [{"kind": "local_parse_error", "line": 3, "message": "';' expected"}],
        "note": FINAL_CHECK_NOTE,
    }
    assert CANARY not in _all_text(messages)
    assert "also run through the same check" in _all_text(messages)


def test_final_check_keeps_failing_program_when_repairs_run_out(fake_plcworld: Path) -> None:
    checker = FakeChecker()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _final(info, BROKEN)  # never fixes it

    record, messages = run_agent(
        "B", "MAT-E01", FunctionModel(model_fn), seed=1, caps=CAPS,
        plcworld_dir=fake_plcworld, checker=checker,
    )  # fmt: skip
    assert record.status == "ok"  # a typed answer came back; it just fails the gate
    assert record.final is not None and record.final.program == BROKEN
    assert record.turns == 3 and len(checker.calls) == 3  # answer + 2 repair turns
    assert record.repairs == 2 and record.final_repair_turns == 2
    assert record.final_check_calls == 3 and record.final_check_failures == 3
    assert record.final_check_passed is False
    assert len(_retry_contents(messages)) == 2


def test_final_check_respects_request_cap(fake_plcworld: Path) -> None:
    checker = FakeChecker()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _final(info, BROKEN)

    caps = AgentCaps(
        max_model_requests=2, max_repairs=5, max_output_tokens=100, max_total_tokens=None
    )
    record, _ = run_agent(
        "B", "MAT-E01", FunctionModel(model_fn), seed=1, caps=caps,
        plcworld_dir=fake_plcworld, checker=checker,
    )  # fmt: skip
    assert record.status == "ok" and record.turns == 2
    assert record.final_repair_turns == 1 and record.final_check_failures == 2
    assert record.final_check_passed is False and record.final is not None


def test_final_check_respects_token_cap(fake_plcworld: Path) -> None:
    checker = FakeChecker()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _final(info, BROKEN)

    # Find the first request's size, then cap the run just above it: the first answer
    # is checked and sent back, and the second request goes over the token cap.
    probe, _ = run_agent(
        "B", "MAT-E01", FunctionModel(model_fn), seed=1, caps=CAPS,
        plcworld_dir=fake_plcworld, checker=FakeChecker(),
    )  # fmt: skip
    first = probe.total_tokens // probe.turns
    caps = AgentCaps(
        max_model_requests=6, max_repairs=5, max_output_tokens=100, max_total_tokens=first + 1
    )
    record, _ = run_agent(
        "B", "MAT-E01", FunctionModel(model_fn), seed=1, caps=caps,
        plcworld_dir=fake_plcworld, checker=checker,
    )  # fmt: skip
    assert record.status == "cap_exceeded" and record.turns == 2
    assert record.final is not None and record.final.program == BROKEN  # last checked
    assert record.final_from_last_check and record.final_check_passed is False
    assert record.final_check_calls == 1 and record.final_repair_turns == 1


def test_variant_a_has_no_final_check(fake_plcworld: Path) -> None:
    checker = FakeChecker()
    calls = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return _final(info, BROKEN)

    record, messages = run_agent(
        "A", "MAT-E01", FunctionModel(model_fn), seed=1, caps=CAPS,
        plcworld_dir=fake_plcworld, checker=checker,
    )  # fmt: skip
    assert calls == 1 and record.turns == 1 and checker.calls == []
    assert record.status == "ok" and record.final is not None
    assert record.final.program == BROKEN
    assert record.final_check_calls == 0 and record.final_check_failures == 0
    assert record.final_check_passed is None and _retry_contents(messages) == []
    assert "same check" not in _all_text(messages)


def test_variant_b_request_cap_ends_run(fake_plcworld: Path) -> None:
    checker = FakeChecker()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _check(GOOD)  # never answers

    caps = AgentCaps(
        max_model_requests=3, max_repairs=5, max_output_tokens=100, max_total_tokens=None
    )
    record, _ = run_agent(
        "B", "MAT-E01", FunctionModel(model_fn), seed=1, caps=caps,
        plcworld_dir=fake_plcworld, checker=checker,
    )  # fmt: skip
    assert record.status == "cap_exceeded"
    assert record.turns == 3 and len(checker.calls) == 3
    assert record.final_from_last_check and record.final is not None
    assert record.final.program == GOOD


def test_variant_b_check_unavailable(fake_plcworld: Path) -> None:
    def broken_checker(task_id: str, program: str) -> sim.CheckResult:
        raise sim.CheckUnavailable("node missing")

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _check(GOOD)

    record, _ = run_agent(
        "B", "MAT-E01", FunctionModel(model_fn), seed=1, caps=CAPS,
        plcworld_dir=fake_plcworld, checker=broken_checker,
    )  # fmt: skip
    assert record.status == "check_unavailable" and record.final is None


def test_text_reply_is_not_accepted_as_answer(fake_plcworld: Path) -> None:
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(GOOD)])

    record, _ = run_agent(
        "A", "MAT-E01", FunctionModel(model_fn), seed=1, caps=CAPS, plcworld_dir=fake_plcworld
    )
    assert record.status != "ok"


# --- run record and cost ------------------------------------------------------


def test_run_record_has_every_field(fake_plcworld: Path) -> None:
    model = TestModel(custom_output_args={"program": GOOD})
    record, _ = run_agent("A", "MAT-E01", model, seed=11, caps=CAPS, plcworld_dir=fake_plcworld)
    data = json.loads(record.model_dump_json())
    assert set(data) == set(RunRecord.model_fields)
    for key in (
        "git_commit",
        "dataset_version",
        "model",
        "prompt_hash",
        "seed",
        "variant",
        "task_id",
        "turns",
        "input_tokens",
        "output_tokens",
        "duration_s",
        "final_program_sha256",
    ):
        assert data[key] is not None, key
    assert data["dataset_version"] == "split-v1"
    assert len(data["prompt_hash"]) == 64
    assert data["seed"] == 11 and data["variant"] == "A" and data["task_id"] == "MAT-E01"
    assert data["usage_reported"] is True
    assert "cost_usd" in data  # None for a model with no price (TestModel)


def test_prompt_hash_differs_by_variant(fake_plcworld: Path) -> None:
    model = TestModel(custom_output_args={"program": GOOD}, call_tools=[])
    a, _ = run_agent("A", "MAT-E01", model, seed=1, caps=CAPS, plcworld_dir=fake_plcworld)
    b, _ = run_agent(
        "B", "MAT-E01", model, seed=1, caps=CAPS, plcworld_dir=fake_plcworld, checker=FakeChecker()
    )
    assert a.prompt_hash != b.prompt_hash
    assert a.user_sha256 == b.user_sha256


def test_cost_from_price_table() -> None:
    prices = {"openai:m": ModelPrice(Decimal("2"), Decimal("8"))}
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=500_000)
    assert cost_usd("openai:m", usage, True, prices) == Decimal("6")
    small = TokenUsage(input_tokens=10, output_tokens=10)
    assert cost_usd("openai:m", small, False, prices) is None
    assert cost_usd("openai:other", small, True, prices) is None
    assert cost_usd("openai:m", small, True, {"openai:m": ModelPrice()}) is None


def test_cost_counts_cached_and_reasoning_tokens() -> None:
    price = ModelPrice(Decimal("1"), Decimal("5"), cached_input_per_mtok_usd=Decimal("0.05"))
    prices = {"openai:m": price}
    # 1M input of which 400k cache reads; 200k output of which 150k reasoning.
    usage = TokenUsage(
        input_tokens=1_000_000,
        output_tokens=200_000,
        cache_read_tokens=400_000,
        reasoning_tokens=150_000,
    )
    # 600k x $1 + 400k x $0.05 + 200k x $5 (reasoning is inside output, billed once)
    assert cost_usd("openai:m", usage, True, prices) == Decimal("1.62")
    # No cached price set: cache reads and writes bill at the input rate.
    plain = {"openai:m": ModelPrice(Decimal("1"), Decimal("5"))}
    usage_w = TokenUsage(input_tokens=1_000_000, output_tokens=0, cache_write_tokens=300_000)
    assert cost_usd("openai:m", usage_w, True, plain) == Decimal("1")


def test_real_price_table_has_pilot_models() -> None:
    from agent.config import PRICES

    haiku = PRICES["anthropic:claude-haiku-5-5"]
    assert haiku.input_per_mtok_usd == Decimal("0.10")
    assert haiku.output_per_mtok_usd == Decimal("0.50")
    terra = PRICES["openai:gpt-6.1-terra"]
    assert terra.cached_input_per_mtok_usd == Decimal("0.05")


def test_cost_recorded_when_price_set(fake_plcworld: Path) -> None:
    model = TestModel(custom_output_args={"program": GOOD})
    prices = {"test:test": ModelPrice(Decimal("1"), Decimal("1"))}
    record, _ = run_agent(
        "A", "MAT-E01", model, seed=1, caps=CAPS, plcworld_dir=fake_plcworld, prices=prices
    )
    assert record.cost_usd == Decimal(record.total_tokens) / Decimal(1_000_000)


def test_final_answer_schema() -> None:
    answer = FinalAnswer(program=GOOD)
    assert answer.assumptions == [] and answer.known_limits == []
    assert answer.tested_conditions == []


# --- integration: real public inputs and the real gate -------------------------


@pytest.mark.integration
@needs_plcworld
def test_real_prompt_has_no_scenario_content() -> None:
    from sim.guard import _official_scenarios

    assert PLCWORLD is not None
    sent: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(messages)
        return _final(info, GOOD)

    run_agent("A", "MAT-E01", FunctionModel(model_fn), seed=1, caps=CAPS, plcworld_dir=PLCWORLD)
    text = _all_text(sent[0])
    assert "PROGRAM Main" in text  # the declaration skeleton is in the public prompt
    for scenario in _official_scenarios(PLCWORLD, "MAT-E01"):
        assert f'"{scenario["id"]}"' not in text and scenario["id"] not in text
    for word in ("stimulus", "parent_path", "mat_easy15_v1_e01", "scenarios/case_"):
        assert word not in text


@pytest.mark.integration
@needs_plcworld
def test_real_variant_b_repairs_with_gate() -> None:
    assert PLCWORLD is not None
    good = (FIXTURES / "mat_e01_program.st").read_text()
    broken = good.replace("    X10 : BOOL;", "    X10 : BOOL", 1)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _tool_returns(messages)
        if not returns:
            return _check(broken)
        if not returns[-1]["ok"]:
            return _check(good)
        return _final(info, good)

    record, messages = run_agent(
        "B", "MAT-E01", FunctionModel(model_fn), seed=1, caps=CAPS, plcworld_dir=PLCWORLD
    )
    assert record.status == "ok" and record.repairs == 1
    first, second = _tool_returns(messages)
    assert not first["ok"] and any(e.get("line") for e in first["errors"])
    assert second == {"ok": True, "errors": []}
    allowed = {"kind", "line", "name", "message"}
    assert all(set(e) <= allowed for e in first["errors"])
