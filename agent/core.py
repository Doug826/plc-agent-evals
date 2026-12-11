"""Variants A and B of the agent, built on pydantic-ai.

A: one model request, no function tools, no check; returns a FinalAnswer.
B: the same prompt plus a check_program(code) tool backed by sim.check (PLCWorld's
   plant-free submission-profile gate), under caps on model requests and repairs.
   Every final answer of B also goes through the same gate (the final check, an
   output validator shared by every variant in FINAL_CHECK_VARIANTS, so C gets it
   too). A failing final answer gets its errors back as a repair turn while the
   caps allow; otherwise the failing program is kept and recorded as such.

The agent only ever sees the public prompt and, in B, the gate's compile/contract
errors (kind, line, name, message). It never sees conditions, scenario files,
evaluator code or grader output.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import time
import uuid
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic_ai import (
    Agent,
    ModelAPIError,
    ModelRetry,
    ModelSettings,
    RunContext,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UsageLimits,
    capture_run_messages,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model

import sim
from agent.config import DEFAULT_CAPS, AgentCaps, ModelPrice, TokenUsage, Variant, cost_usd
from agent.effort import Effort, map_effort
from agent.models import CheckCall, FinalAnswer, RunRecord, RunStatus
from agent.prompt import AssembledPrompt, assemble
from agent.public_inputs import load_public_task
from agent.repo import dataset_version, git_commit, git_dirty

Checker = Callable[[str, str], sim.CheckResult]  # (task_id, program) -> result

CHECK_TOOL = "check_program"
REFUSED_NOTE = "Repair limit reached: this program was not checked. Return your final answer now."
FINAL_CHECK_NOTE = (
    "Your submitted final answer failed the check: its program has the errors listed. "
    "Fix them and submit the corrected final answer."
)
# Variants whose final answer goes through the gate (C joins this when it exists).
FINAL_CHECK_VARIANTS: frozenset[Variant] = frozenset({"B"})


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def default_checker(task_id: str, program: str) -> sim.CheckResult:
    return sim.check(task_id, program)


@dataclass
class Deps:
    task_id: str
    caps: AgentCaps
    checker: Checker
    checks: list[CheckCall] = field(default_factory=list)
    repairs: int = 0
    last_failed: bool = False
    last_program: str | None = None
    passing_shas: set[str] = field(default_factory=set)
    final_check_calls: int = 0
    final_check_failures: int = 0
    final_repair_turns: int = 0


def check_program(ctx: RunContext[Deps], code: str) -> dict[str, Any]:
    """Check a complete ST program without running it.

    Parses `code` and checks it against this task's submission contract
    (declarations, I/O names and types, read-only inputs, supported language
    profile). Returns {"ok": bool, "errors": [{"line", "kind", "name", "message"}]}.
    It does not run the program or simulate the plant.
    """
    deps = ctx.deps
    program_sha = sha256_text(code)
    deps.last_program = code
    is_repair = deps.last_failed
    if is_repair and deps.repairs >= deps.caps.max_repairs:
        deps.checks.append(CheckCall(program_sha256=program_sha, ran=False, is_repair=True))
        return {"ok": False, "errors": [], "note": REFUSED_NOTE}
    result = deps.checker(deps.task_id, code)  # sim.CheckUnavailable ends the run
    if is_repair:
        deps.repairs += 1
    deps.last_failed = not result.ok
    if result.ok:
        deps.passing_shas.add(program_sha)
    deps.checks.append(
        CheckCall(
            program_sha256=program_sha,
            ran=True,
            is_repair=is_repair,
            ok=result.ok,
            n_issues=len(result.issues),
        )
    )
    errors = [issue.model_dump(exclude_none=True) for issue in result.issues]
    return {"ok": result.ok, "errors": errors}


def final_check(ctx: RunContext[Deps], answer: FinalAnswer) -> FinalAnswer:
    """Output validator: run the gate on the submitted program before accepting it.

    On errors, send them back (as a check_program result would show them, plus a
    note) for one more try, if a repair and a model request are left and the
    token cap is not reached. Each such repair turn counts as one repair. When
    nothing is left, the failing answer is accepted and recorded as failing.
    The check after a repair turn is not counted again as a repair.
    """
    deps = ctx.deps
    program = answer.program
    program_sha = sha256_text(program)
    deps.last_program = program
    result = deps.checker(deps.task_id, program)  # sim.CheckUnavailable ends the run
    deps.final_check_calls += 1
    if result.ok:
        deps.passing_shas.add(program_sha)
        deps.last_failed = False
        return answer
    deps.final_check_failures += 1
    caps = deps.caps
    usage = ctx.usage
    tokens_left = caps.max_total_tokens is None or usage.total_tokens < caps.max_total_tokens
    if deps.repairs < caps.max_repairs and usage.requests < caps.max_model_requests and tokens_left:
        deps.repairs += 1
        deps.final_repair_turns += 1
        deps.last_failed = False  # the repair is already counted
        errors = [issue.model_dump(exclude_none=True) for issue in result.issues]
        raise ModelRetry(json.dumps({"ok": False, "errors": errors, "note": FINAL_CHECK_NOTE}))
    deps.last_failed = True
    return answer


def tool_descriptions(variant: Variant) -> dict[str, str]:
    if variant == "B":
        return {CHECK_TOOL: inspect.getdoc(check_program) or ""}
    return {}


def effective_caps(variant: Variant, caps: AgentCaps) -> AgentCaps:
    """A is always a single request with no repairs; output-token caps are shared."""
    if variant == "A":
        return AgentCaps(
            max_model_requests=1,
            max_repairs=0,
            max_output_tokens=caps.max_output_tokens,
            max_total_tokens=caps.max_total_tokens,
        )
    return caps


def build_agent(
    variant: Variant, prompt: AssembledPrompt, caps: AgentCaps = DEFAULT_CAPS
) -> Agent[Deps, FinalAnswer]:
    checked = variant in FINAL_CHECK_VARIANTS
    agent = Agent(
        output_type=FinalAnswer,
        deps_type=Deps,
        system_prompt=prompt.system,
        tools=[check_program] if variant == "B" else [],
        # A must stay one request: no output retries. B may retry a bad answer once,
        # plus once per final-check repair turn (final_check enforces max_repairs).
        retries={"tools": 1, "output": 0 if not checked else 1 + caps.max_repairs},
        defer_model_check=True,
    )
    if checked:
        agent.output_validator(final_check)
    return agent


def model_settings(
    caps: AgentCaps,
    seed: int | None,
    temperature: float | None,
    extra: dict[str, Any] | None = None,
) -> ModelSettings:
    settings = ModelSettings(max_tokens=caps.max_output_tokens)
    if seed is not None:
        settings["seed"] = seed
    if temperature is not None:
        settings["temperature"] = temperature
    for key, value in (extra or {}).items():
        settings[key] = value
    return settings


def _usage(messages: Sequence[ModelMessage]) -> tuple[int, TokenUsage, int, list[str]]:
    responses = [m for m in messages if isinstance(m, ModelResponse)]
    usage = TokenUsage(
        input_tokens=sum(r.usage.input_tokens for r in responses),
        output_tokens=sum(r.usage.output_tokens for r in responses),
        cache_read_tokens=sum(r.usage.cache_read_tokens for r in responses),
        cache_write_tokens=sum(r.usage.cache_write_tokens for r in responses),
        reasoning_tokens=sum(r.usage.output_reasoning_tokens for r in responses),
    )
    tool_calls = sum(
        1
        for r in responses
        for p in r.parts
        if isinstance(p, ToolCallPart) and p.tool_name == CHECK_TOOL
    )
    model_ids = sorted({r.model_name for r in responses if r.model_name})
    return len(responses), usage, tool_calls, model_ids


def _error_text(exc: BaseException) -> str:
    if isinstance(exc, ModelAPIError):
        # Never store an upstream response body: it can hold account details.
        code = getattr(exc, "status_code", None)
        return f"{type(exc).__name__}" + (f" (HTTP {code})" if code else "")
    return f"{type(exc).__name__}: {exc}"[:500]


def model_label(model: str | Model) -> str:
    if isinstance(model, str):
        return model
    return f"{model.system}:{model.model_name}"


def run_agent(
    variant: Variant,
    task_id: str,
    model: str | Model,
    *,
    seed: int | None,
    temperature: float | None = None,
    effort: Effort | None = None,
    caps: AgentCaps = DEFAULT_CAPS,
    plcworld_dir: Path | None = None,
    checker: Checker | None = None,
    prices: dict[str, ModelPrice] | None = None,
) -> tuple[RunRecord, list[ModelMessage]]:
    """Run one variant on one task. Returns the run record and the message transcript.

    Does not check the dev/test split: callers (the CLI) do that first.
    """
    caps = effective_caps(variant, caps)
    plcworld_dir = plcworld_dir or sim.SimConfig.from_env().plcworld_dir
    public = load_public_task(task_id, plcworld_dir)
    prompt = assemble(
        public, variant, caps, FinalAnswer.model_json_schema(), tool_descriptions(variant)
    )
    agent = build_agent(variant, prompt, caps)
    deps = Deps(task_id=task_id, caps=caps, checker=checker or default_checker)
    effort_map = map_effort(model, effort)
    settings = model_settings(caps, seed, temperature, effort_map.settings)
    limits = UsageLimits(
        request_limit=caps.max_model_requests, total_tokens_limit=caps.max_total_tokens
    )

    status: RunStatus = "ok"
    error: str | None = None
    final: FinalAnswer | None = None
    from_last_check = False
    started = time.perf_counter()
    with capture_run_messages() as captured, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = agent.run_sync(
                prompt.user, model=model, deps=deps, model_settings=settings, usage_limits=limits
            )
            final = result.output
            messages = list(result.all_messages())
        except UsageLimitExceeded as exc:
            status, error, messages = "cap_exceeded", _error_text(exc), list(captured)
        except sim.CheckUnavailable as exc:
            status, error, messages = "check_unavailable", _error_text(exc), list(captured)
        except UnexpectedModelBehavior as exc:
            status, error, messages = "output_error", _error_text(exc), list(captured)
        except ModelAPIError as exc:
            status, error, messages = "model_error", _error_text(exc), list(captured)
    duration = time.perf_counter() - started

    if final is None and status in ("cap_exceeded", "output_error") and deps.last_program:
        final = FinalAnswer(program=deps.last_program)
        from_last_check = True

    turns, usage, tool_calls, model_ids = _usage(messages)
    usage_reported = usage.input_tokens + usage.output_tokens > 0
    label = model_label(model)
    final_sha = sha256_text(final.program) if final is not None else None
    checked = variant in FINAL_CHECK_VARIANTS
    record = RunRecord(
        run_id=uuid.uuid4().hex,
        created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=git_commit(),
        git_dirty=git_dirty(),
        dataset_version=dataset_version(),
        plcworld_inputs_version=public.inputs_version,
        variant=variant,
        task_id=task_id,
        model=label,
        model_ids=model_ids,
        prompt_version=prompt.version,
        prompt_hash=prompt.prompt_hash,
        system_sha256=prompt.system_sha256,
        user_sha256=prompt.user_sha256,
        seed=seed,
        temperature=temperature,
        effort=effort,
        effort_sent=effort_map.sent,
        settings_warnings=sorted({*effort_map.warnings, *(str(w.message) for w in caught)}),
        caps=caps.to_dict(),
        status=status,
        error=error,
        turns=turns,
        tool_calls=tool_calls,
        checks=deps.checks,
        repairs=deps.repairs,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        usage_reported=usage_reported,
        cost_usd=cost_usd(label, usage, usage_reported, prices),
        duration_s=duration,
        final=final,
        final_program_sha256=final_sha,
        final_from_last_check=from_last_check,
        final_matches_passing_check=(
            None if variant == "A" or final_sha is None else final_sha in deps.passing_shas
        ),
        final_check_calls=deps.final_check_calls,
        final_check_failures=deps.final_check_failures,
        final_repair_turns=deps.final_repair_turns,
        final_check_passed=(
            None if not checked or final_sha is None else final_sha in deps.passing_shas
        ),
    )
    return record, messages
