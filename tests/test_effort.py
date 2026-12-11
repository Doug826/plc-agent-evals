"""Reasoning effort mapping: per-provider settings, warnings, and the wire request.

Offline: the wire tests point pydantic-ai at a mock HTTP transport that records the
request body and fails, so no request leaves the machine and no key is needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from conftest import CANARY
from pydantic import BaseModel
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

from agent.config import AgentCaps
from agent.core import run_agent
from agent.effort import map_effort, split_model

GOOD = "PROGRAM Main\nVAR\n    X10 : BOOL;\nEND_VAR\nEND_PROGRAM\n"
CAPS = AgentCaps(max_model_requests=2, max_repairs=0, max_output_tokens=100, max_total_tokens=None)


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_haiku_gets_adaptive_thinking_with_effort(effort: Any) -> None:
    m = map_effort("anthropic:claude-haiku-5-5", effort)
    assert m.settings == {"thinking": effort}
    assert m.sent == f"anthropic adaptive thinking, output_config.effort={effort}"
    assert m.warnings == []


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_terra_gets_reasoning_effort(effort: Any) -> None:
    m = map_effort("openai:gpt-6.1-terra", effort)
    assert m.settings == {"thinking": effort}
    assert m.sent == f"openai reasoning_effort={effort}"
    assert m.warnings == []


def test_old_claude_falls_back_to_budget_with_warning() -> None:
    m = map_effort("anthropic:claude-sonnet-4-0", "medium")
    assert m.settings == {"thinking": "medium"}
    assert m.sent is not None and "budget_tokens" in m.sent
    assert m.warnings and "budget" in m.warnings[0]


@pytest.mark.parametrize("model", ["openai:gpt-4o", "test", "function:x", "groq:llama"])
def test_unsupported_is_warned_never_silently_dropped(model: str) -> None:
    m = map_effort(model, "low")
    assert m.settings == {} and m.sent is None
    assert len(m.warnings) == 1 and "not sent" in m.warnings[0]


def test_no_effort_sends_nothing() -> None:
    m = map_effort("openai:gpt-6.1-terra", None)
    assert m.settings == {} and m.sent is None and m.warnings == []


def test_bad_effort_rejected() -> None:
    with pytest.raises(ValueError):
        map_effort("openai:gpt-6.1-terra", "extreme")  # type: ignore[arg-type]


def test_split_model() -> None:
    assert split_model("anthropic:claude-haiku-5-5") == ("anthropic", "claude-haiku-5-5")
    assert split_model("test") == ("", "test")
    assert split_model(TestModel()) == ("test", "test")


# --- what goes on the wire (mock transport, no network) -----------------------


class _Out(BaseModel):
    program: str


def _captured_request(build: Any, effort: str) -> dict[str, Any]:
    seen: list[dict[str, Any]] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return httpx2.Response(400, json={"error": {"type": "x", "message": "mock"}})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    model: Model = build(client)
    settings = ModelSettings(max_tokens=100, **map_effort(model, effort).settings)  # type: ignore[typeddict-item]
    with pytest.raises(Exception):  # noqa: B017 - the mock always fails the call
        Agent(model, output_type=_Out).run_sync("hi", model_settings=settings)
    assert seen, "no request was sent"
    return seen[0]


def test_wire_anthropic_haiku_effort() -> None:
    body = _captured_request(
        lambda c: AnthropicModel(
            "claude-haiku-5-5", provider=AnthropicProvider(api_key="none", http_client=c)
        ),
        "low",
    )
    assert body["thinking"]["type"] == "adaptive"
    assert body["output_config"]["effort"] == "low"


def test_wire_openai_terra_effort() -> None:
    body = _captured_request(
        lambda c: OpenAIResponsesModel(
            "gpt-6.1-terra", provider=OpenAIProvider(api_key="none", http_client=c)
        ),
        "medium",
    )
    assert body["reasoning"]["effort"] == "medium"


# --- run records --------------------------------------------------------------


def test_run_record_keeps_effort_and_warning(fake_plcworld: Path) -> None:
    model = TestModel(custom_output_args={"program": GOOD})
    record, _ = run_agent(
        "A", "MAT-E01", model, seed=1, effort="low", caps=CAPS, plcworld_dir=fake_plcworld
    )
    assert record.effort == "low" and record.effort_sent is None
    assert any("effort=low not sent" in w for w in record.settings_warnings)
    assert CANARY not in record.model_dump_json()


def test_run_record_without_effort(fake_plcworld: Path) -> None:
    model = TestModel(custom_output_args={"program": GOOD})
    record, _ = run_agent("A", "MAT-E01", model, seed=1, caps=CAPS, plcworld_dir=fake_plcworld)
    assert record.effort is None and record.effort_sent is None
    assert not any("effort" in w for w in record.settings_warnings)
