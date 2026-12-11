"""Reasoning effort (--effort low|medium|high), mapped per provider for pydantic-ai.

pydantic-ai has a unified `thinking` model setting that each provider adapter
translates. With the installed version (2.78) and the model profiles it ships:

- OpenAI reasoning models (e.g. gpt-6.1-terra): `thinking=<effort>` is sent as
  `reasoning.effort` ("openai:" is the Responses API in pydantic-ai 2.78). Note that
  "openai-chat:" with a reasoning model is refused by pydantic-ai when tools are used.
- Anthropic models with adaptive thinking and an effort parameter (e.g.
  claude-haiku-5-5): sent as adaptive thinking plus `output_config.effort=<effort>`.
  With thinking on, pydantic-ai asks Claude for native structured output instead of
  forcing the output tool (a forced tool call would switch thinking off).
- Other Anthropic models (older Claude): sent as thinking with a token budget
  (pydantic-ai's ANTHROPIC_THINKING_BUDGET_MAP), with a warning saying so.
- Any model or provider that cannot take it: nothing is sent and a warning is
  recorded in the run record's settings_warnings. It is never dropped silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic_ai.models import Model

Effort = Literal["low", "medium", "high"]
EFFORTS: tuple[Effort, ...] = ("low", "medium", "high")

OPENAI_PROVIDERS = frozenset({"openai", "openai-chat", "openai-responses"})
ANTHROPIC_PROVIDERS = frozenset({"anthropic"})


@dataclass(frozen=True)
class EffortMapping:
    """What one effort level becomes for one model.

    settings: keys to add to ModelSettings (empty when nothing is sent).
    sent: a short description of what goes on the wire, or None.
    warnings: reasons the effort was not sent as asked (recorded in the run record).
    """

    effort: Effort | None
    settings: dict[str, Any] = field(default_factory=dict)
    sent: str | None = None
    warnings: list[str] = field(default_factory=list)


def split_model(model: str | Model) -> tuple[str, str]:
    """(provider, model name) from "provider:name" or a pydantic-ai Model."""
    if isinstance(model, Model):
        return model.system, model.model_name
    provider, sep, name = model.partition(":")
    return (provider, name) if sep else ("", model)


def _anthropic(name: str, effort: Effort) -> EffortMapping:
    from pydantic_ai.profiles.anthropic import anthropic_model_profile

    profile = anthropic_model_profile(name) or {}
    if profile.get("anthropic_supports_effort") and profile.get(
        "anthropic_supports_adaptive_thinking"
    ):
        return EffortMapping(
            effort,
            {"thinking": effort},
            f"anthropic adaptive thinking, output_config.effort={effort}",
        )
    if profile.get("supports_thinking") and not profile.get("anthropic_disallows_budget_thinking"):
        from pydantic_ai.profiles.anthropic import ANTHROPIC_THINKING_BUDGET_MAP

        budget = ANTHROPIC_THINKING_BUDGET_MAP[effort]
        return EffortMapping(
            effort,
            {"thinking": effort},
            f"anthropic thinking budget_tokens={budget}",
            [
                f"effort={effort}: {name} has no adaptive thinking with effort; "
                f"sent as thinking with a {budget}-token budget"
            ],
        )
    return EffortMapping(
        effort, warnings=[f"effort={effort} not sent: {name} does not support thinking/effort"]
    )


def _openai(name: str, effort: Effort) -> EffortMapping:
    from pydantic_ai.profiles.openai import openai_model_profile

    profile = openai_model_profile(name) or {}
    if not profile.get("openai_supports_reasoning"):
        return EffortMapping(
            effort, warnings=[f"effort={effort} not sent: {name} is not a reasoning model"]
        )
    allowed = profile.get("openai_reasoning_efforts")
    if allowed is not None and effort not in allowed:
        return EffortMapping(
            effort,
            warnings=[
                f"effort={effort} not sent: {name} accepts only {', '.join(sorted(allowed))}"
            ],
        )
    return EffortMapping(effort, {"thinking": effort}, f"openai reasoning_effort={effort}")


def map_effort(model: str | Model, effort: Effort | None) -> EffortMapping:
    """Translate an effort level for `model`. None means: send nothing, no warning."""
    if effort is None:
        return EffortMapping(None)
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {EFFORTS}, not {effort!r}")
    provider, name = split_model(model)
    if provider in ANTHROPIC_PROVIDERS:
        return _anthropic(name, effort)
    if provider in OPENAI_PROVIDERS:
        return _openai(name, effort)
    return EffortMapping(
        effort,
        warnings=[f"effort={effort} not sent: no effort mapping for provider {provider or name!r}"],
    )
