"""Offline tests for variant C (the simulate tool), plus one PLCWorld integration test.

No API keys and no real model calls (pydantic-ai FunctionModel). Offline, the fake
PLCWorld folder gets a fake evaluator manifest and official scenarios for MAT-E01,
so sim/guard.py runs for real; only sim.run is replaced by a fake simulator that
returns a grader-side RunResult full of things the agent must never see.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from conftest import CANARY
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_agent import FIXTURES, GOOD, PLCWORLD, FakeChecker, needs_plcworld
from test_public_io import _add_spec, _set_prompt

import sim
from agent.config import AgentCaps
from agent.core import (
    CHECK_TOOL,
    SIM_BAD_VALUE_MSG,
    SIM_CAP_NOTE,
    SIM_UNAVAILABLE_MSG,
    SIMULATE_TOOL,
    effective_caps,
    run_agent,
    simulate_description,
    tool_descriptions,
)
from agent.prompt import assemble
from agent.public_inputs import load_public_task
from sim.models import IOSummary, SignalSummary
from sim.range_rules import TaskRanges, checked_by_consistency, number, start_pulse
from sim.ranges import RANGES, UNRESOLVED

GRIP = "parameters/parent_parameters/grip_seconds"
START = "parameters/start_scan"
IN_RANGE = {GRIP: 0.15, START: 5}
OUT_OF_RANGE = {GRIP: 0.5, START: 5}
UNRESOLVED_TASK = "MAT-M15"


def _test_start_agrees(scenario: Mapping[str, Any]) -> str | None:
    start = scenario["parameters"]["start_scan"]
    if scenario["stimulus"] != [{"scan": 0, "set": {"D10": 1}}, *start_pulse(start)]:
        return "stimulus must agree with parameters/start_scan"
    return None


def _test_stimulus(scenario: dict[str, Any]) -> None:
    start = scenario["parameters"]["start_scan"]
    scenario["stimulus"] = [{"scan": 0, "set": {"D10": 1}}, *start_pulse(start)]


# Test-only ranges for MAT-E01 with two settable fields, one feeding a derive hook (the
# real MAT-E01 now keeps its Start scan fixed, leaving one settable field). These tests
# are about the simulate tool, not about MAT-E01's real ranges (tests/test_guard.py).
_TEST_E01 = TaskRanges(
    rules={
        GRIP: number(0.10, 0.20),
        START: number(1, 100, integer=True),
        "stimulus": checked_by_consistency,
    },
    consistency=_test_start_agrees,
    derive=_test_stimulus,
)


@pytest.fixture(autouse=True)
def _two_field_mat_e01(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("integration") is None:  # real tasks use real ranges
        monkeypatch.setitem(RANGES, "MAT-E01", _TEST_E01)


# Things that sit in official scenarios or grader-side results only.
SECRET_ID = "official_case_SECRET_ID"
SECRET_FIXED = "SECRET_FIXED_PARENT_PATH"
SECRET_RULE = "oracle_SECRET_rule_name"
SECRET_TRACE = "TRACEHASH_SECRET_0123"
SECRET_WORDS = (SECRET_ID, SECRET_FIXED, SECRET_RULE, SECRET_TRACE, "scenario_index", CANARY)

CAPS = AgentCaps(
    max_model_requests=8,
    max_repairs=2,
    max_output_tokens=1000,
    max_total_tokens=None,
    max_simulate_calls=3,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _official(index: int, grip: float, start: int) -> dict[str, Any]:
    return {
        "id": f"{SECRET_ID}_{index}",
        "schema_version": "scenario/0.2",
        "initial": {},
        "faults": [],
        "parameters": {
            "parent_path": SECRET_FIXED,
            "buffer_max": 700.0,
            "parent_parameters": {"grip_seconds": grip},
            "start_scan": start,
        },
        "stimulus": [
            {"scan": 0, "set": {"D10": 1}},
            {"scan": start, "set": {"X10": 1}},
            {"scan": start + 1, "set": {"X10": 0}},
        ],
    }


def _add_public_task(root: Path, task_id: str) -> None:
    """Add a public prompt for task_id to the fake inputs and re-seal them."""
    inputs = root / "inputs"
    rel = f"tasks/material/easy/{task_id}/st-generation.user.md"
    text = f"# {task_id} public prompt\n"
    (inputs / rel).parent.mkdir(parents=True, exist_ok=True)
    (inputs / rel).write_text(text)
    manifest = json.loads((inputs / "manifest.json").read_text())
    manifest["tasks"][task_id] = {"input": rel, "input_sha256": _sha(text.encode())}
    data = json.dumps(manifest).encode()
    (inputs / "manifest.json").write_bytes(data)
    seal = json.loads((inputs / "input-seal.json").read_text())
    seal["manifest.json"] = _sha(data)
    (inputs / "input-seal.json").write_text(json.dumps(seal))


@pytest.fixture
def plcworld_c(fake_plcworld: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """fake_plcworld plus a fake evaluator for MAT-E01 and a public prompt for MAT-E02.

    UNRESOLVED_TASK is marked unresolved here: since 21 Dec no real task is, but the
    fail-closed path must keep working for any task added to UNRESOLVED later."""
    monkeypatch.setitem(UNRESOLVED, UNRESOLVED_TASK, ["stimulus"])
    ev = fake_plcworld / "evaluator"
    officials = [_official(0, 0.10, 3), _official(1, 0.20, 7)]
    rows = [{"id": "MAT-E01", "backend": "priority", "conditions": len(officials)}]
    (ev / "manifest.json").write_text(json.dumps({"tasks": rows}))
    path = ev / "priority" / "runtime" / "engine" / "tasks" / "MAT-E01" / "scenarios.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(officials))
    _add_public_task(fake_plcworld, UNRESOLVED_TASK)
    return fake_plcworld


class FakeSimulator:
    """Stands in for sim.run: records scenarios, returns a grader-side RunResult."""

    def __init__(
        self, *, success: bool = True, infra: str | None = None, events: bool = False
    ) -> None:
        self.success = success
        self.infra = infra  # "status": an infra_error result; "raise": an exception
        self.events = events  # add an I/O summary holding a hidden address and rule
        self.calls: list[tuple[str, dict[str, Any], str]] = []

    def __call__(self, task_id: str, scenario: dict[str, Any], program: str) -> sim.RunResult:
        self.calls.append((task_id, scenario, program))
        if self.infra == "raise":
            raise RuntimeError(f"bridge died {SECRET_TRACE}")
        if self.infra == "status":
            return sim.RunResult(
                task_id=task_id,
                condition_kind="custom",
                scenario_sha256="s" * 64,
                status="infra_error",
                infra_reason=f"process_timeout {SECRET_RULE}",
                duration_s=0.1,
                attempts=3,
                program_sha256=_sha(program.encode()),
            )
        return sim.RunResult(
            task_id=task_id,
            condition_kind="custom",
            scenario_sha256="s" * 64,
            status="ok",
            task_success=self.success,
            safety_violation=False,
            failure_reason=None if self.success else SECRET_RULE,
            failed_rules=[] if self.success else [SECRET_RULE],
            duration_s=0.1,
            attempts=1,
            program_sha256=_sha(program.encode()),
            trace_sha256=SECRET_TRACE,
            raw={"scenario_index": 1, "oracle": SECRET_RULE, "trace_sha256": SECRET_TRACE},
            problem_scans={SECRET_RULE: 4, "false_completion": 2} if self.events else {},
            io_summary=_io_summary() if self.events else None,
        )


SECRET_ADDRESS = "M_SECRET_PLANT_ADDRESS"


def _io_summary() -> IOSummary:
    def sig(on: int | None, off: int | None, final: int) -> SignalSummary:
        return SignalSummary(first_on=on, first_off=off, changes=1, last_change=on, final=final)

    return IOSummary(
        scans=1600,
        signals={"X10": sig(5, 6, 0), "Y2": sig(9, None, 1), SECRET_ADDRESS: sig(1, None, 7)},
    )


def _add_public_io(root: Path) -> None:
    """Give the fake MAT-E01 a public I/O table (X10 input, Y2 output) in prompt and spec."""
    io = [
        {"address": "X10", "direction": "input", "type": "BOOL", "meaning": "Start."},
        {"address": "Y2", "direction": "output", "type": "BOOL", "meaning": "Completion claim."},
    ]
    table = "| X10 | BOOL | input | Start. |\n| Y2 | BOOL | output | Completion claim. |\n"
    _set_prompt(root, "# MAT-E01 public prompt\n\n" + table)
    _add_spec(root, io)


def _visible_text(messages: list[ModelMessage]) -> str:
    chunks: list[str] = []
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, SystemPromptPart | UserPromptPart | ToolReturnPart):
                    chunks.append(str(p.content))
    return "\n".join(chunks)


def _sim_returns(messages: list[ModelMessage]) -> list[Any]:
    return [
        p.content
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.tool_name == SIMULATE_TOOL
    ]


def _simulate(values: dict[str, Any], code: str = GOOD) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(SIMULATE_TOOL, {"code": code, "values": values})])


def _final(info: AgentInfo, tested: list[str], program: str = GOOD) -> ModelResponse:
    args = {"program": program, "assumptions": [], "known_limits": [], "tested_conditions": tested}
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


def _script(steps: list[dict[str, Any]], tested: list[str] | None = None) -> FunctionModel:
    """Call simulate with each values dict in turn, then submit a final answer."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        done = len(_sim_returns(messages))
        if done < len(steps):
            return _simulate(steps[done])
        return _final(info, tested if tested is not None else [])

    return FunctionModel(model_fn, model_name="fake-c")


def _run_c(
    root: Path, model: FunctionModel, *, task: str = "MAT-E01", caps: AgentCaps = CAPS, **kw: Any
) -> tuple[Any, list[ModelMessage]]:
    return run_agent(
        "C", task, model, seed=1, caps=caps, plcworld_dir=root, checker=FakeChecker(), **kw
    )


# --- simulate ------------------------------------------------------------------


def test_in_range_condition_gets_filtered_result(plcworld_c: Path) -> None:
    simulator = FakeSimulator()
    record, messages = _run_c(
        plcworld_c, _script([IN_RANGE], [json.dumps(IN_RANGE)]), simulator=simulator
    )
    assert record.status == "ok" and record.variant == "C"
    ((task_id, scenario, program),) = simulator.calls
    assert task_id == "MAT-E01" and program == GOOD
    assert scenario["id"] == "agent_condition"
    assert scenario["parameters"]["parent_parameters"]["grip_seconds"] == 0.15
    assert scenario["stimulus"][1] == {"scan": 5, "set": {"X10": 1}}  # derived
    (shown,) = _sim_returns(messages)
    assert shown == {
        "status": "ran",
        "task_success": True,
        "safety_violation": False,
        "outcome": "passed",
        "problems": [],
        "events": None,
    }
    assert record.simulation_available is True
    assert record.simulate_calls == 1 and record.simulate_rejected == 0
    assert record.simulate_unavailable == 0 and record.simulate_refused == 0
    (call,) = record.simulate_log
    assert call.outcome == "ran" and call.counted and call.agent_outcome == "passed"
    assert call.values == IN_RANGE
    assert record.tested_conditions_match is True


def test_listing_a_refused_condition_is_still_a_mismatch(plcworld_c: Path) -> None:
    """Only rejected and could_not_run calls count as tried; a call refused over the
    cap was never tried."""
    caps = AgentCaps(8, 2, 1000, None, max_simulate_calls=1)
    tested = [json.dumps(IN_RANGE), json.dumps(OUT_OF_RANGE)]
    record, _ = _run_c(
        plcworld_c, _script([IN_RANGE, OUT_OF_RANGE], tested), caps=caps, simulator=FakeSimulator()
    )
    assert record.simulate_refused == 1
    assert record.tested_conditions_not_simulated == [tested[1]]
    assert record.tested_conditions_match is False


def test_result_never_shows_grader_side_fields(plcworld_c: Path) -> None:
    simulator = FakeSimulator(success=False)
    record, messages = _run_c(plcworld_c, _script([IN_RANGE]), simulator=simulator)
    (shown,) = _sim_returns(messages)
    assert shown["outcome"] == "failed" and shown["problems"] == ["task_requirement_not_met"]
    text = _visible_text(messages)
    for word in SECRET_WORDS:
        assert word not in text, word
    for field in ("official_index", "trace_sha256", "failed_rules", "raw", "scenario_sha256"):
        assert field not in shown
    # The run record (grader side) holds no grader output either.
    dumped = record.model_dump_json()
    for word in (SECRET_RULE, SECRET_TRACE, SECRET_ID, SECRET_FIXED):
        assert word not in dumped


def test_events_show_public_io_only_and_no_grader_words(plcworld_c: Path) -> None:
    _add_public_io(plcworld_c)
    simulator = FakeSimulator(success=False, events=True)
    record, messages = _run_c(plcworld_c, _script([IN_RANGE]), simulator=simulator)
    (shown,) = _sim_returns(messages)
    assert shown["events"] == {
        "scans_run": 1600,
        "completion_flag": {"address": "Y2", "first_on_scan": 9},
        "timeline": ["scan 9: Y2 first on (completion flag)"],
        "output_changes": {"Y2": 1},
        "last_change_scan": {"Y2": 9},
        "unobserved": [],
        "final_values": {"X10": 0, "Y2": 1},
    }
    text = _visible_text(messages)
    for word in (*SECRET_WORDS, SECRET_ADDRESS):
        assert word not in text, word
    # SECRET_RULE has a scan but no public name; false_completion has a scan but was not
    # the verdict's problem: neither reaches the timeline.
    assert shown["problems"] == ["task_requirement_not_met"]
    assert record.simulate_calls == 1


def test_out_of_range_is_rejected_and_counts(plcworld_c: Path) -> None:
    simulator = FakeSimulator()
    record, messages = _run_c(plcworld_c, _script([OUT_OF_RANGE, IN_RANGE]), simulator=simulator)
    rejected, ran = _sim_returns(messages)
    assert rejected["status"] == "rejected" and GRIP in rejected["message"]
    assert set(rejected) == {"status", "message"}
    assert ran["status"] == "ran" and len(simulator.calls) == 1
    assert record.simulate_calls == 2 and record.simulate_rejected == 1
    assert record.simulate_log[0].counted and record.simulate_log[0].outcome == "rejected"
    for word in SECRET_WORDS:
        assert word not in _visible_text(messages)


def test_missing_or_unknown_fields_are_rejected(plcworld_c: Path) -> None:
    record, messages = _run_c(
        plcworld_c, _script([{GRIP: 0.15}, {**IN_RANGE, "id": 0}]), simulator=FakeSimulator()
    )
    first, second = _sim_returns(messages)
    assert first["status"] == "rejected" and "Missing" in first["message"]
    assert second["status"] == "rejected" and "Cannot set" in second["message"]
    assert record.simulate_calls == 2 and record.simulate_rejected == 2


def test_unresolved_task_gets_neutral_message_and_does_not_count(plcworld_c: Path) -> None:
    assert UNRESOLVED_TASK in UNRESOLVED and UNRESOLVED_TASK in RANGES
    simulator = FakeSimulator()
    caps = AgentCaps(8, 2, 1000, None, max_simulate_calls=1)
    record, messages = _run_c(
        plcworld_c,
        _script([{"anything": 1}, {"anything": 2}]),
        task=UNRESOLVED_TASK,
        caps=caps,
        simulator=simulator,
    )
    assert record.status == "ok" and simulator.calls == []
    returns = _sim_returns(messages)
    assert returns == [{"status": "unavailable", "message": SIM_UNAVAILABLE_MSG}] * 2
    assert record.simulation_available is False
    assert record.simulate_calls == 0 and record.simulate_unavailable == 2
    assert not any(c.counted for c in record.simulate_log)


def test_guard_setup_error_is_neutral_and_not_counted(fake_plcworld: Path) -> None:
    """MAT-E01 has ranges, but no official scenarios to read: GuardSetupError."""
    simulator = FakeSimulator()
    record, messages = _run_c(fake_plcworld, _script([IN_RANGE]), simulator=simulator)
    (shown,) = _sim_returns(messages)
    assert shown == {"status": "unavailable", "message": SIM_UNAVAILABLE_MSG}
    assert simulator.calls == [] and record.simulate_calls == 0
    (call,) = record.simulate_log
    assert call.outcome == "unavailable" and not call.counted
    assert call.reason is not None and "GuardSetupError" in call.reason  # recorded only
    assert "GuardSetupError" not in _visible_text(messages)
    assert "official scenarios" not in _visible_text(messages)


@pytest.mark.parametrize("infra", ["status", "raise"])
def test_simulator_infra_error_is_recorded_and_not_counted(plcworld_c: Path, infra: str) -> None:
    """An infrastructure fault is not the program's: shown as could_not_run, free, recorded."""
    simulator = FakeSimulator(infra=infra)
    caps = AgentCaps(8, 2, 1000, None, max_simulate_calls=1)
    record, messages = _run_c(
        plcworld_c,
        _script([IN_RANGE, IN_RANGE], [json.dumps(IN_RANGE)]),
        caps=caps,
        simulator=simulator,
    )
    returns = _sim_returns(messages)
    assert [r["status"] for r in returns] == ["could_not_run", "could_not_run"]
    assert all(set(r) == {"status", "message"} for r in returns)
    assert len(simulator.calls) == 2  # the cap of 1 was never used up
    assert record.status == "ok" and record.simulate_calls == 0
    assert record.simulate_infra_errors == 2 and record.simulation_available is True
    assert all(c.outcome == "could_not_run" and not c.counted for c in record.simulate_log)
    assert all(c.reason for c in record.simulate_log)  # recorded, never shown
    for word in SECRET_WORDS:
        assert word not in _visible_text(messages)
    # could_not_run gave no result: listed apart, not as a condition never tried
    assert record.tested_conditions_did_not_run and not record.tested_conditions_not_simulated


def test_guard_setup_error_marks_run_without_simulation(fake_plcworld: Path) -> None:
    record, _ = _run_c(fake_plcworld, _script([IN_RANGE]), simulator=FakeSimulator())
    assert record.simulation_available is False


def test_a_records_the_configured_simulate_cap() -> None:
    caps = AgentCaps(8, 2, 1000, None, max_simulate_calls=7)
    assert effective_caps("A", caps).max_simulate_calls == 7


def test_simulate_cap_refuses_further_calls(plcworld_c: Path) -> None:
    simulator = FakeSimulator()
    caps = AgentCaps(8, 2, 1000, None, max_simulate_calls=2)
    record, messages = _run_c(
        plcworld_c, _script([OUT_OF_RANGE, IN_RANGE, IN_RANGE]), caps=caps, simulator=simulator
    )
    returns = _sim_returns(messages)
    assert returns[2] == {"status": "refused", "message": SIM_CAP_NOTE}
    assert len(simulator.calls) == 1
    assert record.simulate_calls == 2 and record.simulate_refused == 1


def test_request_cap_stops_c(plcworld_c: Path) -> None:
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _simulate(IN_RANGE)

    caps = AgentCaps(3, 2, 1000, None, max_simulate_calls=10)
    record, _ = _run_c(plcworld_c, FunctionModel(model_fn), caps=caps, simulator=FakeSimulator())
    assert record.status == "cap_exceeded" and record.turns == 3
    assert record.simulate_calls <= 3
    assert record.final is not None and record.final_from_last_check
    assert record.tested_conditions_match is None  # the agent wrote no answer


def test_c_shares_caps_with_b() -> None:
    from agent.core import effective_caps

    assert effective_caps("C", CAPS) == effective_caps("B", CAPS) == CAPS


def test_tested_conditions_cross_check(plcworld_c: Path) -> None:
    other = {GRIP: 0.12, START: 9}
    tested = [
        json.dumps({START: 5, GRIP: 0.15}),  # simulated (key order does not matter)
        json.dumps(other),  # never simulated
        json.dumps(OUT_OF_RANGE),  # rejected: tried but did not run
        "grip 0.15 s, start at scan 5",  # not JSON
    ]
    record, _ = _run_c(
        plcworld_c, _script([IN_RANGE, OUT_OF_RANGE], tested), simulator=FakeSimulator()
    )
    assert record.tested_conditions_unparsed == [tested[3]]
    assert record.tested_conditions_not_simulated == [tested[1]]
    assert record.tested_conditions_did_not_run == [tested[2]]
    assert record.simulated_not_listed == 0
    assert record.tested_conditions_match is False


def test_listing_a_rejected_condition_is_not_a_mismatch(plcworld_c: Path) -> None:
    """B vs C seed 1 at v4 (run 21 Dec): all 23 'not simulated' entries were rejected attempts."""
    tested = [json.dumps(IN_RANGE), json.dumps(OUT_OF_RANGE)]
    record, _ = _run_c(
        plcworld_c, _script([IN_RANGE, OUT_OF_RANGE], tested), simulator=FakeSimulator()
    )
    assert record.tested_conditions_did_not_run == [tested[1]]
    assert record.tested_conditions_not_simulated == []
    assert record.tested_conditions_match is True


def test_simulated_but_not_listed(plcworld_c: Path) -> None:
    record, _ = _run_c(plcworld_c, _script([IN_RANGE], []), simulator=FakeSimulator())
    assert record.simulated_not_listed == 1 and record.tested_conditions_match is False


def test_c_has_final_check(plcworld_c: Path) -> None:
    checker = FakeChecker()
    record, _ = run_agent(
        "C",
        "MAT-E01",
        _script([]),
        seed=1,
        caps=CAPS,
        plcworld_dir=plcworld_c,
        checker=checker,
        simulator=FakeSimulator(),
    )
    assert record.final_check_calls == 1 and record.final_check_passed is True
    assert checker.calls == [GOOD]


# --- prompt and tool description -------------------------------------------------


def test_tool_description_lists_settable_fields_only(plcworld_c: Path) -> None:
    text = simulate_description("MAT-E01")
    assert GRIP in text and START in text
    for word in ("stimulus", "parent_path", "buffer_max", "0.1", "0.2", SECRET_ID):
        assert word not in text, word
    assert "not available" in simulate_description(UNRESOLVED_TASK)
    assert "not available" in simulate_description("NO-SUCH-TASK")


def test_c_sees_both_tools_and_prompt_v5(plcworld_c: Path) -> None:
    seen: list[AgentInfo] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info)
        return _final(info, [])

    record, messages = _run_c(plcworld_c, FunctionModel(model_fn), simulator=FakeSimulator())
    names = {t.name for t in seen[0].function_tools}
    assert names == {CHECK_TOOL, SIMULATE_TOOL}
    sim_tool = next(t for t in seen[0].function_tools if t.name == SIMULATE_TOOL)
    assert sim_tool.description == simulate_description("MAT-E01")
    assert record.prompt_version == "v5"
    text = _visible_text(messages)
    assert "Simulation tool" in text and "at most 3 times" in text
    assert "I/O event summary" in text and "Scans count from 0" in text
    assert '"events"' in (sim_tool.description or "")
    assert "tested_conditions: leave this as an empty list" not in text
    for word in SECRET_WORDS:
        assert word not in text


def test_a_and_b_prompt_content_unchanged_from_v2(plcworld_c: Path) -> None:
    task = load_public_task("MAT-E01", plcworld_c)
    schema: dict[str, Any] = {}
    for variant in ("A", "B"):
        tools = tool_descriptions(variant, "MAT-E01")
        v2 = assemble(task, variant, CAPS, schema, tools, version="v2")
        v3 = assemble(task, variant, CAPS, schema, tools, version="v3")
        v4 = assemble(task, variant, CAPS, schema, tools, version="v4")
        v5 = assemble(task, variant, CAPS, schema, tools, version="v5")
        assert v2.system == v3.system == v4.system == v5.system
        assert v2.user == v3.user == v4.user == v5.user
        assert SIMULATE_TOOL not in tools


def test_prompt_hash_differs_for_c(plcworld_c: Path) -> None:
    model = _script([])
    c, _ = _run_c(plcworld_c, model, simulator=FakeSimulator())
    b, _ = run_agent(
        "B", "MAT-E01", model, seed=1, caps=CAPS, plcworld_dir=plcworld_c, checker=FakeChecker()
    )
    assert c.prompt_hash != b.prompt_hash and b.prompt_version == "v5"


def test_b_unchanged_has_no_simulate(plcworld_c: Path) -> None:
    seen: list[AgentInfo] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info)
        return _final(info, [])

    record, _ = run_agent(
        "B",
        "MAT-E01",
        FunctionModel(model_fn),
        seed=1,
        caps=CAPS,
        plcworld_dir=plcworld_c,
        checker=FakeChecker(),
    )
    assert {t.name for t in seen[0].function_tools} == {CHECK_TOOL}
    assert record.simulation_available is None and record.simulate_log == []
    assert record.simulate_calls == 0 and record.tested_conditions_match is None


# --- integration -------------------------------------------------------------------


@pytest.mark.integration
@needs_plcworld
def test_real_variant_c_simulates_mat_e01() -> None:
    assert PLCWORLD is not None
    program = (FIXTURES / "mat_e01_program.st").read_text()

    real = {GRIP: 0.15}  # the real MAT-E01 ranges: the Start scan is kept fixed

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not _sim_returns(messages):
            return _simulate(real, program)
        return _final(info, [json.dumps(real)], program)

    record, messages = run_agent(
        "C", "MAT-E01", FunctionModel(model_fn), seed=1, caps=CAPS, plcworld_dir=PLCWORLD
    )
    (shown,) = _sim_returns(messages)
    assert shown["status"] == "ran" and shown["outcome"] == "passed", shown
    keys = {"status", "task_success", "safety_violation", "outcome", "problems", "events"}
    assert set(shown) == keys
    events = shown["events"]
    assert events["completion_flag"]["address"] == "Y2"
    assert events["completion_flag"]["first_on_scan"] is not None
    assert set(events["final_values"]) == {"X10", "D10", "Y2", "Y20", "X20"}
    assert record.status == "ok" and record.simulate_calls == 1
    assert record.final_check_passed is True and record.tested_conditions_match is True


def test_wrong_type_value_is_a_counted_rejection_not_a_crash(plcworld_c: Path) -> None:
    """A string where a number belongs used to raise inside the derive hook and end the run."""
    simulator = FakeSimulator()
    record, messages = _run_c(plcworld_c, _script([{**IN_RANGE, START: "5"}]), simulator=simulator)
    (shown,) = _sim_returns(messages)
    assert shown == {"status": "rejected", "message": SIM_BAD_VALUE_MSG}
    assert record.status == "ok" and simulator.calls == []
    assert record.simulate_calls == 1 and record.simulate_rejected == 1
    (call,) = record.simulate_log
    assert call.counted and call.reason is not None and "Error" in call.reason  # recorded only
    assert "Error" not in _visible_text(messages)


def test_parallel_simulate_calls_cannot_exceed_the_cap(plcworld_c: Path) -> None:
    """Several simulate calls in one model response share the cap; none slips past it."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not _sim_returns(messages):
            call = {"code": GOOD, "values": IN_RANGE}
            return ModelResponse(parts=[ToolCallPart(SIMULATE_TOOL, call) for _ in range(3)])
        return _final(info, [])

    simulator = FakeSimulator()
    caps = AgentCaps(8, 2, 1000, None, max_simulate_calls=1)
    record, messages = _run_c(
        plcworld_c, FunctionModel(model_fn, model_name="fake-c"), caps=caps, simulator=simulator
    )
    statuses = sorted(r["status"] for r in _sim_returns(messages))
    assert statuses == ["ran", "refused", "refused"]
    assert len(simulator.calls) == 1 and record.simulate_calls == 1


def test_tool_description_states_study_conventions() -> None:
    from sim.ranges import AGENT_NOTES, STUDY_CONVENTIONS

    assert set(AGENT_NOTES) == set(STUDY_CONVENTIONS)
    for task_id, note in AGENT_NOTES.items():
        assert note in simulate_description(task_id), task_id
    text = simulate_description("MAT-H01")
    assert "a_release_s must be one of 0, 1, 2, 3, 4, 5" in text
    assert "exit_ready_s must be one of 0, 10, 30, 60, 85" in text
    assert "scan 5" in simulate_description("MAT-M15")
    for task_id in ("MOT-H01", "MOT-H02", "MOT-H04", "MOT-H07", "MOT-H09", "MOT-H11"):
        assert "1 to 4 requests" in simulate_description(task_id), task_id
    assert "set for this study" not in simulate_description("MAT-E01")


def test_stimulus_shape_is_shown_for_request_word_tasks() -> None:
    """B vs C seed 1 at v4 (run 21 Dec): 12 of C's 32 rejected calls had the stimulus
    in the wrong shape."""
    text = simulate_description("MAT-M15")
    assert '[{"scan": 0, "set": {"D10": <value>}}]' in text
    assert "Start pulse is added for you" in text
    assert '"stimulus" is a list' not in simulate_description("MOT-E14")
    assert '"D14": <value>' in simulate_description("MAT-M05")


def test_stimulus_rejection_names_the_registers() -> None:
    from sim.ranges import RANGES

    problem = RANGES["MAT-M15"].rules["stimulus"]({"D10": 2})
    assert problem and '"D10": <value>' in problem


def test_every_stimulus_example_names_registers_and_is_shown() -> None:
    from sim.range_rules import stimulus_example
    from sim.ranges import RANGES

    shown = []
    for task_id, ranges in RANGES.items():
        rule = ranges.rules.get("stimulus")
        example = stimulus_example(rule) if rule is not None else None
        if example is None:
            continue
        shown.append(task_id)
        assert "{...}" not in example and '"D10": <value>' in example, task_id
        assert example in simulate_description(task_id), task_id
    assert sorted(shown) == ["MAT-E03", "MAT-M01", "MAT-M05", "MAT-M06", "MAT-M15"]
