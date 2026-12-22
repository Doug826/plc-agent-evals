"""Variants A, B and C of the agent, built on pydantic-ai.

A: one model request, no function tools, no check; returns a FinalAnswer.
B: the same prompt plus a check_program(code) tool backed by sim.check (PLCWorld's
   plant-free submission-profile gate), under caps on model requests and repairs.
   Every final answer of B also goes through the same gate (the final check, an
   output validator shared by every variant in FINAL_CHECK_VARIANTS, so C gets it
   too). A failing final answer gets its errors back as a repair turn while the
   caps allow; otherwise the failing program is kept and recorded as such.
C: everything B has, plus a simulate(code, values) tool that runs the program on a
   condition the agent designs inside the task's published ranges (sim/ranges.py),
   through sim/guard.py exactly as its docstring says. Same caps object as B, plus
   max_simulate_calls (a call the guard rejects counts; "not available" does not).

The agent only ever sees the public prompt, in B and C the gate's compile/contract
errors (kind, line, name, message), and in C guard.filter_for_agent's view of runs
of its own conditions, or a guard rejection message. It never sees official
conditions or their indices, scenario files, evaluator code or grader output.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic_ai import (
    Agent,
    ModelAPIError,
    ModelRetry,
    ModelSettings,
    RunContext,
    Tool,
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
from agent.models import (
    CheckCall,
    FinalAnswer,
    FinalAnswerC,
    RunRecord,
    RunStatus,
    SimulateCall,
    SimulateOutcome,
)
from agent.prompt import AssembledPrompt, assemble
from agent.public_inputs import load_public_task
from agent.repo import dataset_version, git_commit, git_dirty
from sim import guard
from sim.range_rules import stimulus_example
from sim.ranges import AGENT_NOTES, RANGES, UNRESOLVED

Checker = Callable[[str, str], sim.CheckResult]  # (task_id, program) -> result
# (task_id, scenario, program) -> grader-side result; only ever passed to filter_for_agent.
Simulator = Callable[[str, dict[str, Any], str], sim.RunResult]

CHECK_TOOL = "check_program"
SIMULATE_TOOL = "simulate"
SIM_UNAVAILABLE_MSG = "Simulation is not available for this task."
SIM_BAD_VALUE_MSG = (
    "Rejected: every value must be a number (true or false for on/off fields) inside the "
    "range the task states."
)
SIM_INFRA_MSG = "The simulator could not run this condition. Try again."
SIM_CAP_NOTE = "Simulate limit reached: this condition was not run."
REFUSED_NOTE = "Repair limit reached: this program was not checked. Return your final answer now."
FINAL_CHECK_NOTE = (
    "Your submitted final answer failed the check: its program has the errors listed. "
    "Fix them and submit the corrected final answer."
)
# Variants whose final answer goes through the gate.
FINAL_CHECK_VARIANTS: frozenset[Variant] = frozenset({"B", "C"})
# Variants with the check_program tool.
CHECK_TOOL_VARIANTS: frozenset[Variant] = frozenset({"B", "C"})


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def default_checker(task_id: str, program: str) -> sim.CheckResult:
    return sim.check(task_id, program)


def default_simulator(config: sim.SimConfig) -> Simulator:
    def run(task_id: str, scenario: dict[str, Any], program: str) -> sim.RunResult:
        return sim.run(task_id, scenario, program, config=config)

    return run


def simulation_available(task_id: str) -> bool:
    """False for tasks with no ranges, or with fields Doug has not decided (UNRESOLVED)."""
    return task_id in RANGES and task_id not in UNRESOLVED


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
    simulator: Simulator | None = None  # C only
    sim_config: sim.SimConfig | None = None
    simulations: list[SimulateCall] = field(default_factory=list)
    simulate_used: int = 0  # counted against caps.max_simulate_calls
    # Pydantic AI may run several tool calls from one response at once; simulate calls
    # are run one at a time so the cap check and the count cannot race.
    sim_lock: threading.Lock = field(default_factory=threading.Lock)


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


def simulate(ctx: RunContext[Deps], code: str, values: dict[str, Any]) -> dict[str, Any]:
    """Run `code` on the condition given by `values` (C only).

    Exactly the flow of sim/guard.py: build_condition, check_condition, sim.run,
    filter_for_agent. The agent gets filter_for_agent's dict, a guard rejection
    message, or a neutral "not available" / cap note; never a RunResult.
    Calls are serialised (see Deps.sim_lock).
    """
    with ctx.deps.sim_lock:
        return _simulate(ctx.deps, code, values)


def _simulate(deps: Deps, code: str, values: dict[str, Any]) -> dict[str, Any]:
    program_sha = sha256_text(code)
    deps.last_program = code

    def record(outcome: SimulateOutcome, counted: bool, **extra: Any) -> None:
        deps.simulations.append(
            SimulateCall(
                program_sha256=program_sha,
                values=dict(values),
                outcome=outcome,
                counted=counted,
                **extra,
            )
        )

    def unavailable(reason: str) -> dict[str, Any]:
        record("unavailable", False, reason=reason[:500])
        return {"status": "unavailable", "message": SIM_UNAVAILABLE_MSG}

    if not simulation_available(deps.task_id) or deps.simulator is None:
        return unavailable("no ranges" if deps.task_id not in RANGES else "unresolved ranges")
    if deps.simulate_used >= deps.caps.max_simulate_calls:
        record("refused", False)
        return {"status": "refused", "message": SIM_CAP_NOTE}
    try:
        scenario = guard.build_condition(deps.task_id, values, config=deps.sim_config)
        guard.check_condition(deps.task_id, scenario, config=deps.sim_config)
    except guard.ConditionRejected as exc:
        deps.simulate_used += 1
        message = str(exc)
        record("rejected", True, reason=message)
        return {"status": "rejected", "message": message}
    except guard.GuardSetupError as exc:
        return unavailable(f"{type(exc).__name__}: {exc}")
    except (TypeError, ValueError, ArithmeticError) as exc:
        # A value of the wrong type (e.g. "5" for a number) can fail inside a derive
        # hook before the range check. Counted like any rejection; the internal error
        # text is recorded, never shown.
        deps.simulate_used += 1
        record("rejected", True, reason=f"{SIM_BAD_VALUE_MSG} | {type(exc).__name__}: {exc}"[:500])
        return {"status": "rejected", "message": SIM_BAD_VALUE_MSG}
    try:
        result = deps.simulator(deps.task_id, scenario, code)
    except Exception as exc:  # infrastructure fault: not the program's, not counted
        record(
            "could_not_run", False, reason=f"simulator_exception: {type(exc).__name__}: {exc}"[:500]
        )
        return {"status": "could_not_run", "message": SIM_INFRA_MSG}
    shown = guard.filter_for_agent(result, config=deps.sim_config)
    if shown.get("status") != "ran":
        # Infrastructure error: shown as could_not_run, recorded, not counted against C.
        record("could_not_run", False, reason=(result.infra_reason or "unknown")[:500])
        return shown
    deps.simulate_used += 1
    record("ran", True, agent_outcome=shown.get("outcome"))
    return shown


def simulate_description(task_id: str) -> str:
    """The simulate tool's description for one task: settable field names only."""
    note = ""
    if simulation_available(task_id):
        fields = ", ".join(RANGES[task_id].settable())
        stimulus = RANGES[task_id].rules.get("stimulus")
        example = stimulus_example(stimulus) if stimulus is not None else None
        if example is not None:
            note += (
                f'\n"stimulus" is a list with one entry giving the request words at scan 0: '
                f"{example}. The Start pulse is added for you."
            )
        if task_id in AGENT_NOTES:
            note += (
                "\nNot stated in the specification, so set for this study: " + AGENT_NOTES[task_id]
            )
    else:
        fields = "none (simulation is not available for this task)"
    return (
        "Run a complete ST program in the plant simulator on a condition you design.\n"
        "code: the complete program. values: an object with a value for every settable "
        "field below, keyed by its path; each value must be inside the range the task "
        "specification states. Every other part of the condition is filled in for you.\n"
        'Returns {"status": "ran", "outcome": "passed" | "failed" | "program_error", '
        '"task_success", "safety_violation", "problems": [...], "events": {...} | null} '
        '(plus "program_error" text when the program could not run, and then no events), '
        'or {"status": "rejected" | "unavailable" '
        '| "could_not_run" | "refused", "message": ...}. A rejected condition still uses '
        "one of your simulate calls; could_not_run does not.\n"
        '"events" summarises the I/O of your own run, or is null on tasks whose simulator '
        'does not report I/O: {"scans_run", "completion_flag": {"address", "first_on_scan"}, '
        '"timeline": [lines "scan <n>: <output> first on" | "first off" (BOOL outputs), '
        '"scan <n>: <output> first non-zero" | "first back to 0" (numeric outputs), '
        '"scan <n>: problem: <problem>"] (only each output\'s first on and first off; at most '
        '20 lines in scan order, then "... N more"), "output_changes": {<output>: scans that '
        'changed it}, "last_change_scan": {<output>: last scan that changed it}, '
        '"unobserved": [addresses the simulator does not record], "final_values": '
        "{<address>: value after the last scan}}. Addresses are those of the task's I/O "
        "table, and only recorded addresses appear; scans count from 0; a problem has a scan "
        "only where one is available.\n"
        f"Settable fields for this task: {fields}{note}"
    )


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


def tool_descriptions(variant: Variant, task_id: str | None = None) -> dict[str, str]:
    tools: dict[str, str] = {}
    if variant in CHECK_TOOL_VARIANTS:
        tools[CHECK_TOOL] = inspect.getdoc(check_program) or ""
    if variant == "C":
        if task_id is None:
            raise ValueError("variant C's tool descriptions depend on the task")
        tools[SIMULATE_TOOL] = simulate_description(task_id)
    return tools


def output_type(variant: Variant) -> type[FinalAnswer]:
    return FinalAnswerC if variant == "C" else FinalAnswer


def effective_caps(variant: Variant, caps: AgentCaps) -> AgentCaps:
    """A is always a single request with no repairs; output-token caps are shared."""
    if variant == "A":
        return AgentCaps(
            max_model_requests=1,
            max_repairs=0,
            max_output_tokens=caps.max_output_tokens,
            max_total_tokens=caps.max_total_tokens,
            max_simulate_calls=caps.max_simulate_calls,
        )
    return caps


def build_agent(
    variant: Variant,
    prompt: AssembledPrompt,
    caps: AgentCaps = DEFAULT_CAPS,
    task_id: str | None = None,
) -> Agent[Deps, FinalAnswer]:
    checked = variant in FINAL_CHECK_VARIANTS
    tools: list[Tool[Deps]] = []
    if variant in CHECK_TOOL_VARIANTS:
        tools.append(Tool(check_program, name=CHECK_TOOL))
    if variant == "C":
        descriptions = tool_descriptions(variant, task_id)
        tools.append(Tool(simulate, name=SIMULATE_TOOL, description=descriptions[SIMULATE_TOOL]))
    agent: Agent[Deps, FinalAnswer] = Agent(
        output_type=output_type(variant),
        deps_type=Deps,
        system_prompt=prompt.system,
        tools=tools,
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
        if isinstance(p, ToolCallPart) and p.tool_name in (CHECK_TOOL, SIMULATE_TOOL)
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
    simulator: Simulator | None = None,
    prices: dict[str, ModelPrice] | None = None,
) -> tuple[RunRecord, list[ModelMessage]]:
    """Run one variant on one task. Returns the run record and the message transcript.

    Does not check the dev/test split: callers (the CLI) do that first.
    simulator (C only) replaces sim.run, for tests; the guard is always used.
    """
    caps = effective_caps(variant, caps)
    # Read the simulator settings only when they are needed, so a bad PLC_SIM_*
    # setting cannot break an A or B run that was given its PLCWorld folder.
    sim_config: sim.SimConfig | None = None
    if variant == "C" or plcworld_dir is None:
        env_config = sim.SimConfig.from_env()
        sim_config = (
            env_config if plcworld_dir is None else replace(env_config, plcworld_dir=plcworld_dir)
        )
        plcworld_dir = sim_config.plcworld_dir
    public = load_public_task(task_id, plcworld_dir)
    answer_type = output_type(variant)
    prompt = assemble(
        public,
        variant,
        caps,
        answer_type.model_json_schema(),
        tool_descriptions(variant, task_id),
    )
    agent = build_agent(variant, prompt, caps, task_id)
    deps = Deps(task_id=task_id, caps=caps, checker=checker or default_checker)
    if variant == "C":
        assert sim_config is not None
        deps.sim_config = sim_config
        deps.simulator = simulator or default_simulator(sim_config)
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
    cross = _cross_check(final, from_last_check, deps.simulations) if variant == "C" else None
    sims = deps.simulations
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
        # False also when the guard could not be set up during the run, so such runs
        # are excluded with the tasks that have no ranges.
        simulation_available=(
            simulation_available(task_id) and not any(c.outcome == "unavailable" for c in sims)
            if variant == "C"
            else None
        ),
        simulate_calls=deps.simulate_used,
        simulate_rejected=sum(c.outcome == "rejected" for c in sims),
        simulate_unavailable=sum(c.outcome == "unavailable" for c in sims),
        simulate_refused=sum(c.outcome == "refused" for c in sims),
        simulate_infra_errors=sum(c.outcome == "could_not_run" for c in sims),
        simulate_log=sims,
        **(cross or {}),
    )
    return record, messages


def _canonical(value: Any) -> str:
    def norm(v: Any) -> Any:
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items()}
        if isinstance(v, list):
            return [norm(x) for x in v]
        return v

    return json.dumps(norm(value), sort_keys=True, separators=(",", ":"))


def _cross_check(
    final: FinalAnswer | None, from_last_check: bool, sims: Sequence[SimulateCall]
) -> dict[str, Any]:
    """Compare C's tested_conditions with the conditions the guard accepted and ran.

    tested_conditions_match is None when the agent wrote no answer of its own.
    """
    accepted = {_canonical(c.values) for c in sims if c.outcome == "ran"}
    attempted = {_canonical(c.values) for c in sims if c.outcome in ("rejected", "could_not_run")}
    listed: set[str] = set()
    unparsed: list[str] = []
    not_simulated: list[str] = []
    listed_did_not_run: list[str] = []
    entries = final.tested_conditions if final is not None and not from_last_check else []
    for entry in entries:
        try:
            parsed = json.loads(entry)
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict):
            unparsed.append(entry[:500])
            continue
        key = _canonical(parsed)
        listed.add(key)
        if key in accepted:
            continue
        if key in attempted:  # a call that did not run (rejected or could_not_run): counted apart
            listed_did_not_run.append(entry[:500])
        else:
            not_simulated.append(entry[:500])
    not_listed = len(accepted - listed)
    own_answer = final is not None and not from_last_check
    return {
        "tested_conditions_unparsed": unparsed,
        "tested_conditions_not_simulated": not_simulated,
        "tested_conditions_did_not_run": listed_did_not_run,
        "simulated_not_listed": not_listed,
        "tested_conditions_match": (
            (not unparsed and not not_simulated and not_listed == 0) if own_answer else None
        ),
    }
