"""Cost/quality pilot: variants x models x reasoning efforts on a set of dev tasks.

    uv run python -m agent.pilot --dry-run                  # pilot 1: plan and estimate
    uv run python -m agent.pilot                            # pilot 1: run, grade, summarise
    uv run python -m agent.pilot --preset hard --dry-run    # hard pilot: plan and estimate
    uv run python -m agent.pilot --preset hard              # hard pilot: run, grade, summarise

Presets (--preset): "pilot1" (default; 10 easy-to-hard dev tasks, results/pilot/) and
"hard" (8 dev tasks GPT-5.5 failed in PLCWorld's released records, three models at
medium effort, results/pilot-hard/). --models, --efforts, --tasks and --out-dir
override the preset.

Steps:
1. Plan every (model, effort, variant, task) run and estimate its cost from the
   public prompt size: a typical case and a worst case (every request uses the
   full output cap). Stops if the worst case is over --max-usd, or if a model has
   no price in agent.config.PRICES (its worst case would be unknown).
2. Runs sequentially, appending to results/pilot/runs.jsonl. Resumable: a run
   already recorded is skipped. A model error is retried once, never more (also
   across restarts). Stops early if recorded spend reaches --max-usd.
3. Grades each run's final program on every official condition of its task
   (evals.grade_run), appending to <out-dir>/grades.jsonl. Resumable; --grade-jobs
   programs are graded in parallel (the simulator wrapper retries transient bridge
   timeouts itself).
4. Prints and writes <out-dir>/summary.md.

Only dev-split tasks are allowed; test and quarantine tasks are refused (CLAUDE.md rule 2).
API keys come from the environment (.env); they are never read or printed here.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from agent.config import (
    DEFAULT_CAPS,
    PRICES,
    USD_TO_GBP_APPROX,
    VARIANTS,
    AgentCaps,
    ModelPrice,
    TokenUsage,
    Variant,
    cost_usd,
)
from agent.effort import EFFORTS, Effort
from agent.models import GradeRecord, RunRecord
from agent.repo import REPO_ROOT, TaskNotAllowed, locked_tasks, read_split

DEFAULT_MODELS = ("anthropic:claude-haiku-5-5", "openai:gpt-6.1-terra")
# C is allowed with --variants but not run by default (the presets were planned for A and B).
DEFAULT_VARIANTS: tuple[Variant, ...] = ("A", "B")
DEFAULT_EFFORTS: tuple[Effort, ...] = ("low", "medium")
DEFAULT_SEED = 1
DEFAULT_MAX_USD = 8.0
DEFAULT_GRADE_JOBS = 2
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "pilot"

# Ten dev tasks: 4 Easy, 4 Medium, 2 Hard, 2 of each tier per family where possible,
# chosen so grading is fast. Timed 11 Dec 2026 in native mode: official condition 0
# of every dev task with PLCWorld's saved gpt-5.5 repeat-01 program (repeat-02 for
# MOT-H07, whose repeat-01 program fails the parse gate in 0.4 s and so says nothing
# about speed). Seconds per condition:
#   Hard:   MOT-H01 10.6, MAT-H09 23.4, MOT-H07 28.5 (98.8 with repeat-03), MAT-H01 45.2,
#           MAT-H07 56.3, MOT-H11 79.1, MOT-H04 83.4, MOT-H09 87.7, MOT-H02 89.0,
#           MAT-H05 113.4, MAT-H02 123.3, MAT-H06 140.6
#   Medium: MOT-M20 0.9, MOT-M01 1.5, MOT-M04 1.5, MAT-M01 2.4, MAT-M06 2.6, others 1.8-16.9
#   Easy:   MOT-E* 0.6-1.0, MAT-E* 1.1-1.9
# The fastest per family and tier are taken. Range coverage does not matter here,
# because A and B never use custom conditions. Grading all official conditions of one program on
# these ten tasks takes about 4 minutes in total (MAT-H09 about 2.3, MOT-H01 about 1).
PILOT_TASKS: tuple[str, ...] = (
    "MAT-E08",
    "MAT-E10",
    "MOT-E07",
    "MOT-E08",
    "MAT-M01",
    "MAT-M06",
    "MOT-M01",
    "MOT-M20",
    "MAT-H09",
    "MOT-H01",
)

# Caps for pilot 1 (11 Dec), kept as run. Lower than agent.config.DEFAULT_CAPS so
# that the worst case of that plan stayed under the default --max-usd. A total-token
# cap bounds B; a B run stopped by it is still graded on its last checked program
# (final_from_last_check).
PILOT_CAPS = AgentCaps(
    max_model_requests=4,
    max_repairs=2,
    max_output_tokens=16384,
    max_total_tokens=60000,
)

# Hard pilot: eight dev tasks where PLCWorld's released gpt-5.5 records score 0%
# (the eleven such dev tasks are MAT-H01, MAT-H05, MAT-H06, MAT-H07, MOT-H02, MOT-H04,
# MOT-H09, MOT-H11, MOT-M04, MOT-M13, MOT-M19). There is no 0% MAT Medium task, so the
# Medium tasks are all MOT; all three are taken because they grade in seconds. Of the
# Hard tasks the slowest to grade are left out: MAT-H05 (9 conditions x ~113 s),
# MAT-H06 (9 x ~141 s) and MOT-H02 (3 x 89.3 s, the slowest MOT Hard).
# Expected grading seconds per program: official condition 0 timed natively on
# 11 Dec 2026 with the saved gpt-5.5 repeat-01 program, times the task's number of
# official conditions. Rough: a different program can end a condition sooner or later.
HARD_GRADE_SECONDS: dict[str, float] = {
    "MAT-H01": 6 * 43.1,
    "MAT-H07": 11 * 60.2,
    "MOT-H04": 3 * 83.2,
    "MOT-H09": 3 * 85.6,
    "MOT-H11": 3 * 73.9,
    "MOT-M04": 5 * 1.5,
    "MOT-M13": 5 * 2.6,
    "MOT-M19": 5 * 2.5,
}
HARD_TASKS: tuple[str, ...] = tuple(HARD_GRADE_SECONDS)
HARD_MODELS = (
    "anthropic:claude-haiku-5-5",
    "openai:gpt-6.1-terra",
    "anthropic:claude-sonnet-5-5",
)
# Haiku reached the 16384 output cap at medium effort in pilot 1, so the hard pilot
# allows 32768 per request. The run total (input + output over all requests) fits
# one full-length request plus two typical ones on the longest prompts (~14k tokens);
# a B run stopped by it is graded on its last checked program.
HARD_CAPS = AgentCaps(
    max_model_requests=4,
    max_repairs=2,
    max_output_tokens=32768,
    max_total_tokens=120_000,
)


@dataclass(frozen=True)
class Preset:
    name: str
    models: tuple[str, ...]
    efforts: tuple[Effort, ...]
    tasks: tuple[str, ...]
    caps: AgentCaps
    out_dir: Path
    grade_seconds: dict[str, float] = field(default_factory=dict)  # per program, if timed


# All 40 dev tasks at the shared caps (agent.config.DEFAULT_CAPS), Terra at medium effort.
DEV_TASKS: tuple[str, ...] = tuple(read_split()["dev"])
DEV_MODELS = ("openai:gpt-6.1-terra",)

PRESETS: dict[str, Preset] = {
    "pilot1": Preset("pilot1", DEFAULT_MODELS, DEFAULT_EFFORTS, PILOT_TASKS, PILOT_CAPS,
                     DEFAULT_OUT_DIR),
    "hard": Preset("hard", HARD_MODELS, ("medium",), HARD_TASKS, HARD_CAPS,
                   REPO_ROOT / "results" / "pilot-hard", HARD_GRADE_SECONDS),
    "dev": Preset("dev", DEV_MODELS, ("medium",), DEV_TASKS, DEFAULT_CAPS,
                  REPO_ROOT / "results" / "dev", HARD_GRADE_SECONDS),
}  # fmt: skip

# Typical-case assumptions for the estimate (not measurements: the pilot measures them).
TYPICAL_OUTPUT_TOKENS: dict[str, int] = {"none": 3000, "low": 4000, "medium": 7000, "high": 12000}
TYPICAL_B_REQUESTS = 3  # check, maybe one repair, final answer
TOOL_RETURN_TOKENS = 300  # a check_program result added to the context
CHARS_PER_TOKEN_TYPICAL = 4.0
CHARS_PER_TOKEN_WORST = 3.0

# Full-plan projection: 2,000 runs split evenly over A, B and C; C costs 1.2 x B.
FULL_PLAN_RUNS = 2000
FULL_PLAN_MIX = {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
C_COST_FACTOR = 1.2


@dataclass(frozen=True)
class PlannedRun:
    model: str
    effort: Effort | None
    variant: Variant
    task_id: str
    seed: int

    def key(self) -> tuple[str, str | None, str, str, int]:
        return (self.model, self.effort, self.variant, self.task_id, self.seed)


def record_key(record: RunRecord) -> tuple[str, str | None, str, str, int | None]:
    return (record.model, record.effort, record.variant, record.task_id, record.seed)


def check_dev_tasks(tasks: Iterable[str], split: dict[str, Any] | None = None) -> list[str]:
    """Return the tasks if all are dev-split; raise TaskNotAllowed for test, quarantine
    or unknown tasks."""
    split = split or read_split()
    tasks = list(tasks)
    locked = locked_tasks(split)
    test = [t for t in tasks if t in locked]
    if test:
        raise TaskNotAllowed(
            f"test-split tasks refused (the test and quarantine splits are locked): {test}"
        )
    unknown = [t for t in tasks if t not in split["dev"]]
    if unknown:
        raise TaskNotAllowed(f"not dev-split tasks: {unknown}")
    return tasks


def make_plan(
    models: Sequence[str],
    efforts: Sequence[Effort | None],
    variants: Sequence[Variant],
    tasks: Sequence[str],
    seed: int,
) -> list[PlannedRun]:
    return [
        PlannedRun(m, e, v, t, seed)
        for m in models
        for e in efforts
        for v in variants
        for t in tasks
    ]


# --- cost estimate -----------------------------------------------------------


def simulate_tokens(
    prompt_tokens: int, output_per_request: int, requests: int, caps: AgentCaps
) -> TokenUsage:
    """Tokens of a conversation where every request adds its output (and a tool
    return) to the context, stopped by the request and total-token caps."""
    total_in = total_out = 0
    context = prompt_tokens
    for _ in range(min(requests, caps.max_model_requests)):
        total_in += context
        total_out += output_per_request
        if caps.max_total_tokens is not None and total_in + total_out > caps.max_total_tokens:
            break
        context += output_per_request + TOOL_RETURN_TOKENS
    return TokenUsage(input_tokens=total_in, output_tokens=total_out)


@dataclass(frozen=True)
class RunEstimate:
    typical: TokenUsage
    worst: TokenUsage
    typical_usd: Decimal | None
    worst_usd: Decimal | None


def estimate_run(
    run: PlannedRun,
    prompt_chars: int,
    caps: AgentCaps,
    prices: dict[str, ModelPrice],
) -> RunEstimate:
    from agent.core import effective_caps

    caps = effective_caps(run.variant, caps)
    typical_out = min(TYPICAL_OUTPUT_TOKENS[run.effort or "none"], caps.max_output_tokens)
    typical = simulate_tokens(
        round(prompt_chars / CHARS_PER_TOKEN_TYPICAL),
        typical_out,
        1 if run.variant == "A" else TYPICAL_B_REQUESTS,
        caps,
    )
    worst = simulate_tokens(
        round(prompt_chars / CHARS_PER_TOKEN_WORST),
        caps.max_output_tokens,
        caps.max_model_requests,
        caps,
    )
    return RunEstimate(
        typical,
        worst,
        cost_usd(run.model, typical, True, prices),
        cost_usd(run.model, worst, True, prices),
    )


def prompt_chars(task_id: str, variant: Variant, caps: AgentCaps, plcworld_dir: Path) -> int:
    """Characters the model sees on the first request: prompt, output schema, tools."""
    from agent.core import effective_caps, output_type, tool_descriptions
    from agent.prompt import assemble
    from agent.public_inputs import load_public_task

    schema = output_type(variant).model_json_schema()
    tools = tool_descriptions(variant, task_id)
    prompt = assemble(
        load_public_task(task_id, plcworld_dir),
        variant,
        effective_caps(variant, caps),
        schema,
        tools,
    )
    extra = len(json.dumps(schema)) + sum(len(d) for d in tools.values())
    return len(prompt.system) + len(prompt.user) + extra


@dataclass(frozen=True)
class PlanEstimate:
    runs: int
    typical_usd: Decimal
    worst_usd: Decimal
    unpriced_models: list[str]
    per_group: dict[tuple[str, str | None, str], tuple[Decimal, Decimal]]
    max_run_worst_usd: Decimal = Decimal(0)  # the most one run can cost

    def spend_bound(self, max_usd: Decimal) -> Decimal:
        """Most the pilot can spend: the spend stop is checked before each run, so
        the last run may overshoot --max-usd by at most one run's worst case."""
        return min(self.worst_usd, max_usd + self.max_run_worst_usd)


def estimate_plan(
    plan: Sequence[PlannedRun],
    chars: Callable[[str, Variant], int],
    caps: AgentCaps = PILOT_CAPS,
    prices: dict[str, ModelPrice] | None = None,
) -> PlanEstimate:
    prices = PRICES if prices is None else prices
    typical = worst = max_run = Decimal(0)
    unpriced: set[str] = set()
    groups: dict[tuple[str, str | None, str], tuple[Decimal, Decimal]] = {}
    for run in plan:
        est = estimate_run(run, chars(run.task_id, run.variant), caps, prices)
        if est.typical_usd is None or est.worst_usd is None:
            unpriced.add(run.model)
            continue
        typical += est.typical_usd
        worst += est.worst_usd
        max_run = max(max_run, est.worst_usd)
        key = (run.model, run.effort, run.variant)
        t, w = groups.get(key, (Decimal(0), Decimal(0)))
        groups[key] = (t + est.typical_usd, w + est.worst_usd)
    return PlanEstimate(len(plan), typical, worst, sorted(unpriced), groups, max_run)


def gbp(usd: Decimal | float) -> str:
    return f"~£{Decimal(str(usd)) * USD_TO_GBP_APPROX:.2f}"


def format_estimate(est: PlanEstimate, caps: AgentCaps) -> str:
    lines = [
        f"Caps: {caps.max_output_tokens} output tokens per request; B: up to "
        f"{caps.max_model_requests} requests, {caps.max_repairs} repairs, "
        f"{caps.max_total_tokens} total tokens per run.",
        "Estimated cost (USD list prices; GBP at a fixed approximate rate):",
        f"  {'model':32} {'effort':7} {'var':3} {'typical':>9} {'worst':>9}",
    ]
    for (model, effort, variant), (t, w) in sorted(est.per_group.items(), key=str):
        lines.append(f"  {model:32} {effort or '-':7} {variant:3} {t:>9.3f} {w:>9.3f}")
    lines.append(
        f"  TOTAL {est.runs} runs: typical ${est.typical_usd:.2f} ({gbp(est.typical_usd)}), "
        f"worst case ${est.worst_usd:.2f} ({gbp(est.worst_usd)})"
    )
    lines.append(
        f"  Most one run can cost: ${est.max_run_worst_usd:.3f} ({gbp(est.max_run_worst_usd)})"
    )
    if est.unpriced_models:
        lines.append(f"  No price for: {', '.join(est.unpriced_models)}")
    return "\n".join(lines)


def format_grading(plan: Sequence[PlannedRun], seconds: dict[str, float], jobs: int) -> str:
    """Expected grading time from per-program timings (one run = one program)."""
    lines = [f"Expected grading time ({jobs} parallel job(s); rough, from timed conditions):"]
    total = 0.0
    for task in dict.fromkeys(p.task_id for p in plan):
        n = sum(1 for p in plan if p.task_id == task)
        per = seconds.get(task)
        if per is None:
            lines.append(f"  {task}: {n} programs, not timed")
            continue
        total += per * n
        lines.append(f"  {task}: {n} programs x {per / 60:.1f} min = {per * n / 60:.0f} min")
    lines.append(
        f"  TOTAL {total / 3600:.1f} h of grading, about {total / 3600 / max(jobs, 1):.1f} h "
        f"wall clock with {jobs} job(s)"
    )
    return "\n".join(lines)


# --- running -----------------------------------------------------------------

Runner = Callable[[PlannedRun], tuple[RunRecord, list[Any]]]
Grader = Callable[[RunRecord], GradeRecord]


def read_jsonl(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_runs(path: Path) -> list[RunRecord]:
    return [RunRecord.model_validate_json(line) for line in read_jsonl(path)]


def read_grades(path: Path) -> list[GradeRecord]:
    return [GradeRecord.model_validate_json(line) for line in read_jsonl(path)]


def append_jsonl(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def is_quota_error(record: RunRecord) -> bool:
    """The provider refused a request for exhausted quota, credit or billing (OpenAI's
    HTTP 429 insufficient_quota, Anthropic's low credit balance): not the model's fault,
    and waiting or retrying won't help."""
    return record.status == "model_error" and "ModelQuotaExceededError" in (record.error or "")


class QuotaExhausted(Exception):
    """run_plan stopped because the provider's quota or credit ran out."""


def attempts_left(run: PlannedRun, records: Sequence[RunRecord]) -> int:
    """0 if done (a non-model-error record exists, or two model errors); else 1 or 2.

    Quota errors are not attempts: the run was cut short by billing, not by the model,
    so it is run again once credit is added (seeds 2 and 3 of 22 Dec were lost this
    way). Its cost, if any, still counts towards the spend stop."""
    mine = [r for r in records if record_key(r) == run.key() and not is_quota_error(r)]
    if any(r.status != "model_error" for r in mine):
        return 0
    return max(0, 2 - len(mine))


def chosen_records(plan: Sequence[PlannedRun], records: Sequence[RunRecord]) -> list[RunRecord]:
    """One record per planned run: the last that is not a model error, else the last
    that is not a quota error; a run with only quota errors is left out."""
    out: list[RunRecord] = []
    for run in plan:
        mine = [r for r in records if record_key(r) == run.key()]
        if not mine:
            continue
        good = [r for r in mine if r.status != "model_error"]
        real = [r for r in mine if not is_quota_error(r)]
        picked = good or real
        if picked:  # a run with only quota errors never really ran: left out, like unrun ones
            out.append(picked[-1])
    return out


def spent_usd(records: Iterable[RunRecord]) -> Decimal:
    return sum((r.cost_usd for r in records if r.cost_usd is not None), Decimal(0))


def default_runner(caps: AgentCaps, out_dir: Path) -> Runner:
    from pydantic_ai.messages import ModelMessagesTypeAdapter

    from agent.core import run_agent

    def run(planned: PlannedRun) -> tuple[RunRecord, list[Any]]:
        record, messages = run_agent(
            planned.variant,
            planned.task_id,
            planned.model,
            seed=planned.seed,
            effort=planned.effort,
            caps=caps,
        )
        transcripts = out_dir / "transcripts"
        transcripts.mkdir(parents=True, exist_ok=True)
        (transcripts / f"{record.run_id}.json").write_bytes(
            ModelMessagesTypeAdapter.dump_json(messages, indent=2)
        )
        return record, messages

    return run


def run_plan(
    plan: Sequence[PlannedRun],
    runs_path: Path,
    runner: Runner,
    max_usd: Decimal,
    log: Callable[[str], None] = print,
) -> list[RunRecord]:
    """Run every planned run not yet recorded. Returns all records in runs_path.

    Raises QuotaExhausted at the first quota error: every later run would fail the
    same way, and their records would read as model failures."""
    records = read_runs(runs_path)
    planned_keys = {p.key() for p in plan}
    for i, planned in enumerate(plan, 1):
        spent = spent_usd(r for r in records if record_key(r) in planned_keys)
        if spent >= max_usd:
            log(f"Stopping: recorded spend ${spent:.2f} reached --max-usd ${max_usd}.")
            break
        left = attempts_left(planned, records)
        if left == 0:
            continue
        for attempt in range(left):
            record, _ = runner(planned)
            append_jsonl(runs_path, record.model_dump_json())
            records.append(record)
            log(
                f"[{i}/{len(plan)}] {planned.model} {planned.effort or '-'} {planned.variant} "
                f"{planned.task_id}: {record.status} in={record.input_tokens} "
                f"out={record.output_tokens} ${record.cost_usd} {record.duration_s:.1f}s"
                + (" (retry)" if attempt else "")
                + (
                    f" simulate={record.simulate_calls} rejected={record.simulate_rejected}"
                    f" unavailable={record.simulate_unavailable}"
                    f" infra={record.simulate_infra_errors}"
                    if record.variant == "C"
                    else ""
                )
            )
            for warning in record.settings_warnings:
                log(f"    settings warning: {warning}")
            if is_quota_error(record):
                raise QuotaExhausted(
                    f"Stopping: {planned.model}'s provider refused the request for exhausted "
                    "quota or credit. Add credit, then run the same command again: it "
                    "resumes, and runs stopped by this are run again."
                )
            if record.status != "model_error":
                break
    return records


def grade_all(
    records: Sequence[RunRecord],
    grades_path: Path,
    grader: Grader,
    log: Callable[[str], None] = print,
    jobs: int = 1,
) -> list[GradeRecord]:
    """Grade every record not yet in grades_path, `jobs` programs at a time.

    Each grade is appended as soon as it finishes (from this thread only), so an
    interrupted run loses at most the grades in flight and resumes from the file.
    """
    grades = read_grades(grades_path)
    done = {g.run_id for g in grades}
    todo = [r for r in records if r.run_id not in done]
    todo = list({r.run_id: r for r in todo}.values())

    def save(record: RunRecord, grade: GradeRecord) -> None:
        append_jsonl(grades_path, grade.model_dump_json())
        grades.append(grade)
        u = sum(1 for c in grade.conditions if c.U)
        n = len(grade.conditions)
        log(f"graded {record.run_id[:8]} {record.task_id} {record.variant}: U {u}/{n}")

    if jobs <= 1:
        for record in todo:
            save(record, grader(record))
        return grades
    errors: list[BaseException] = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(grader, r): r for r in todo}
        for future in as_completed(futures):
            record = futures[future]
            try:
                grade = future.result()
            except Exception as exc:  # keep the other grades; rerun resumes this one
                errors.append(exc)
                log(f"grading {record.run_id[:8]} {record.task_id} failed: {exc!r}")
                continue
            save(record, grade)
    if errors:
        raise errors[0]
    return grades


# --- summary -----------------------------------------------------------------


@dataclass
class GroupSummary:
    model: str
    effort: str | None
    variant: str
    runs: int
    statuses: dict[str, int]
    mean_in: float
    max_in: int
    mean_out: float
    max_out: int
    mean_reasoning: float
    mean_cost_usd: float | None
    mean_seconds: float
    condition_success: float | None
    conditions_scored: int
    task_success: float | None
    runs_scored: int
    safety_violation_rate: float | None
    infra_errors: int
    mean_checks: float | None
    request_cap_hits: int | None
    repair_cap_hits: int | None
    # Final check (variants in agent.core.FINAL_CHECK_VARIANTS; None otherwise)
    mean_final_checks: float | None = None
    runs_final_check_failed: int | None = None  # runs with at least one failed final check
    mean_final_repair_turns: float | None = None
    final_passed: int | None = None  # runs whose recorded program passed the gate
    # Simulate tool (C only; None otherwise)
    mean_simulate_calls: float | None = None  # counted calls (ran or rejected)
    mean_simulate_rejected: float | None = None
    runs_simulation_unavailable: int | None = None  # task had no usable ranges
    runs_tested_conditions_mismatch: int | None = None  # tested_conditions vs calls made
    runs_listing_unrun: int | None = None  # listed a call that did not run (v5 on)


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def summarize(
    records: Sequence[RunRecord],
    grades: Sequence[GradeRecord],
    n_conditions: dict[str, int],
) -> list[GroupSummary]:
    """Per model x effort x variant. A run with no final program counts as failing
    every official condition of its task. Conditions with infrastructure errors are
    left out of the rates (counted in infra_errors); a run with any is left out of
    task success."""
    from agent.core import FINAL_CHECK_VARIANTS

    by_run = {g.run_id: g for g in grades}
    groups: dict[tuple[str, str | None, str], list[RunRecord]] = {}
    for r in records:
        groups.setdefault((r.model, r.effort, r.variant), []).append(r)
    out: list[GroupSummary] = []
    for (model, effort, variant), rs in sorted(groups.items(), key=str):
        statuses: dict[str, int] = {}
        for r in rs:
            statuses[r.status] = statuses.get(r.status, 0) + 1
        costs = [float(r.cost_usd) for r in rs if r.cost_usd is not None]
        u_pass = u_total = v_true = v_total = infra = 0
        task_pass = task_total = 0
        for r in rs:
            grade = by_run.get(r.run_id)
            if grade is None:
                continue
            if r.final is None or not grade.conditions:
                u_total += n_conditions.get(r.task_id, 0)
                task_total += 1
                continue
            scored = [c for c in grade.conditions if c.status == "ok" and c.U is not None]
            infra += len(grade.conditions) - len(scored)
            u_total += len(scored)
            u_pass += sum(1 for c in scored if c.U)
            v_total += sum(1 for c in grade.conditions if c.V is not None)
            v_true += sum(1 for c in grade.conditions if c.V)
            if len(scored) == len(grade.conditions):
                task_total += 1
                task_pass += all(c.U for c in scored)
        is_b = variant in ("B", "C")  # variants with the check_program tool
        is_c = variant == "C"
        checked = variant in FINAL_CHECK_VARIANTS
        out.append(
            GroupSummary(
                model=model,
                effort=effort,
                variant=variant,
                runs=len(rs),
                statuses=statuses,
                mean_in=_mean([r.input_tokens for r in rs]),
                max_in=max(r.input_tokens for r in rs),
                mean_out=_mean([r.output_tokens for r in rs]),
                max_out=max(r.output_tokens for r in rs),
                mean_reasoning=_mean([r.reasoning_tokens for r in rs]),
                mean_cost_usd=_mean(costs) if len(costs) == len(rs) else None,
                mean_seconds=_mean([r.duration_s for r in rs]),
                condition_success=u_pass / u_total if u_total else None,
                conditions_scored=u_total,
                task_success=task_pass / task_total if task_total else None,
                runs_scored=task_total,
                safety_violation_rate=v_true / v_total if v_total else None,
                infra_errors=infra,
                mean_checks=_mean([len(r.checks) for r in rs]) if is_b else None,
                request_cap_hits=sum(r.status == "cap_exceeded" for r in rs) if is_b else None,
                repair_cap_hits=(
                    sum(any(not c.ran for c in r.checks) for r in rs) if is_b else None
                ),
                mean_final_checks=_mean([r.final_check_calls for r in rs]) if checked else None,
                runs_final_check_failed=(
                    sum(r.final_check_failures > 0 for r in rs) if checked else None
                ),
                mean_final_repair_turns=(
                    _mean([r.final_repair_turns for r in rs]) if checked else None
                ),
                final_passed=sum(bool(r.final_check_passed) for r in rs) if checked else None,
                mean_simulate_calls=_mean([r.simulate_calls for r in rs]) if is_c else None,
                mean_simulate_rejected=_mean([r.simulate_rejected for r in rs]) if is_c else None,
                runs_simulation_unavailable=(
                    sum(r.simulation_available is False for r in rs) if is_c else None
                ),
                runs_tested_conditions_mismatch=(
                    sum(r.tested_conditions_match is False for r in rs) if is_c else None
                ),
                runs_listing_unrun=(
                    sum(bool(r.tested_conditions_did_not_run) for r in rs) if is_c else None
                ),
            )
        )
    return out


def project_full_plan(
    summaries: Sequence[GroupSummary],
) -> dict[tuple[str, str | None], float | None]:
    """Projected USD for FULL_PLAN_RUNS runs per model x effort (C = measured C if the
    pilot ran it, else C_COST_FACTOR x B)."""
    costs: dict[tuple[str, str | None], dict[str, float | None]] = {}
    for s in summaries:
        costs.setdefault((s.model, s.effort), {})[s.variant] = s.mean_cost_usd
    out: dict[tuple[str, str | None], float | None] = {}
    for key, by_variant in costs.items():
        a, b = by_variant.get("A"), by_variant.get("B")
        if a is None or b is None:
            out[key] = None
            continue
        c = by_variant.get("C")  # measured C cost when the pilot ran C
        per_run = {"A": a, "B": b, "C": c if c is not None else b * C_COST_FACTOR}
        out[key] = FULL_PLAN_RUNS * sum(FULL_PLAN_MIX[v] * per_run[v] for v in FULL_PLAN_MIX)
    return out


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _num(x: float | None, fmt: str = ".0f") -> str:
    return "-" if x is None else format(x, fmt)


def render_final_checks(summaries: Sequence[GroupSummary]) -> list[str]:
    rows = [s for s in summaries if s.mean_final_checks is not None]
    if not rows:
        return []
    lines = [
        "",
        "## Final check",
        "",
        "Every final answer of a checked variant goes through the check_program gate; "
        "a failing one gets its errors back while a repair and a request are left. "
        "check_program calls are the agent's own calls to the tool.",
        "",
        "| model | effort | var | runs | mean check_program calls | mean final checks "
        "| runs with a failed final check | mean final repair turns "
        "| submitted program passed |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in rows:
        passed = s.final_passed or 0
        lines.append(
            f"| {s.model} | {s.effort or '-'} | {s.variant} | {s.runs} "
            f"| {_num(s.mean_checks, '.2f')} | {_num(s.mean_final_checks, '.2f')} "
            f"| {_num(s.runs_final_check_failed, 'd')} "
            f"| {_num(s.mean_final_repair_turns, '.2f')} "
            f"| {passed}/{s.runs} ({_pct(passed / s.runs if s.runs else None)}) |"
        )
    return lines


def render_simulate(summaries: Sequence[GroupSummary]) -> list[str]:
    rows = [s for s in summaries if s.mean_simulate_calls is not None]
    if not rows:
        return []
    lines = [
        "",
        "## Simulate (C)",
        "",
        "Counted calls are those that ran or that the guard rejected. Runs without "
        "simulation are on tasks without usable ranges (none in sim/ranges.py at present); they "
        "still ran, with every simulate call answered 'not available'. A mismatch is a "
        "run whose tested_conditions list a condition never passed to simulate, cannot be "
        "read, or leave out one that ran. Listing a call that was rejected or could not run "
        "is counted apart (records before v5 counted it as a mismatch).",
        "",
        "| model | effort | var | runs | mean simulate calls | mean rejected "
        "| runs without simulation | tested_conditions mismatches "
        "| runs listing a call that did not run |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in rows:
        lines.append(
            f"| {s.model} | {s.effort or '-'} | {s.variant} | {s.runs} "
            f"| {_num(s.mean_simulate_calls, '.2f')} | {_num(s.mean_simulate_rejected, '.2f')} "
            f"| {_num(s.runs_simulation_unavailable, 'd')} "
            f"| {_num(s.runs_tested_conditions_mismatch, 'd')} "
            f"| {_num(s.runs_listing_unrun, 'd')} |"
        )
    return lines


def render_summary(
    summaries: Sequence[GroupSummary], caps: AgentCaps, title: str = "Pilot summary"
) -> str:
    lines = [
        f"# {title}",
        "",
        "Costs are USD list prices (agent.config.PRICES); GBP uses a fixed approximate rate "
        f"of {USD_TO_GBP_APPROX} GBP per USD. Caps: {caps.to_dict()}.",
        "",
        "## Tokens, cost and time per run",
        "",
        "| model | effort | var | runs | statuses | mean in | max in | mean out | max out "
        "| mean reasoning | mean $/run | mean s |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        statuses = ", ".join(f"{k} {v}" for k, v in sorted(s.statuses.items()))
        lines.append(
            f"| {s.model} | {s.effort or '-'} | {s.variant} | {s.runs} | {statuses} "
            f"| {s.mean_in:.0f} | {s.max_in} | {s.mean_out:.0f} | {s.max_out} "
            f"| {s.mean_reasoning:.0f} | {_num(s.mean_cost_usd, '.4f')} | {s.mean_seconds:.1f} |"
        )
    lines += [
        "",
        "## Quality",
        "",
        "Condition success: official conditions passed / scored (a run with no program "
        "fails all its task's conditions). Task success: runs passing every condition. "
        "Safety: conditions with a violation / conditions where the plant ran.",
        "",
        "| model | effort | var | condition success | task success | safety violations "
        "| infra errors | B mean checks | B request/token cap hit | B repair cap hit |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {s.model} | {s.effort or '-'} | {s.variant} "
            f"| {_pct(s.condition_success)} ({s.conditions_scored}) "
            f"| {_pct(s.task_success)} ({s.runs_scored}) "
            f"| {_pct(s.safety_violation_rate)} | {s.infra_errors} "
            f"| {_num(s.mean_checks, '.2f')} | {_num(s.request_cap_hits, 'd')} "
            f"| {_num(s.repair_cap_hits, 'd')} |"
        )
    lines += render_final_checks(summaries)
    lines += render_simulate(summaries)
    lines += [
        "",
        f"## Projected cost of the full plan ({FULL_PLAN_RUNS} runs)",
        "",
        "Assumes the runs split evenly over A, B and C, and C costs "
        f"{C_COST_FACTOR} x B per run unless C was measured, at this pilot's caps and "
        "mean cost per run.",
        "",
        "| model | effort | projected USD | approx GBP |",
        "| --- | --- | ---: | ---: |",
    ]
    for (model, effort), usd in sorted(project_full_plan(summaries).items(), key=str):
        usd_text = "-" if usd is None else f"{usd:.2f}"
        gbp_text = "-" if usd is None else f"{usd * float(USD_TO_GBP_APPROX):.2f}"
        lines.append(f"| {model} | {effort or '-'} | {usd_text} | {gbp_text} |")
    return "\n".join(lines) + "\n"


# --- CLI ---------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agent.pilot",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--preset", choices=sorted(PRESETS), default="pilot1", help="default %(default)s"
    )
    parser.add_argument("--models", nargs="+", help="default: the preset's")
    parser.add_argument("--efforts", nargs="+", choices=EFFORTS, help="default: the preset's")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=list(DEFAULT_VARIANTS),
        help="default: A B (C is allowed)",
    )
    parser.add_argument("--tasks", nargs="+", help="default: the preset's")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true", help="print the plan and estimate only")
    parser.add_argument(
        "--max-usd",
        type=float,
        default=DEFAULT_MAX_USD,
        help="stop starting new runs once recorded spend reaches this (default %(default)s)",
    )
    parser.add_argument(
        "--max-worst-usd",
        type=float,
        default=None,
        help="refuse to start if the plan's worst case is over this (default: --max-usd)",
    )
    parser.add_argument(
        "--grade-jobs",
        type=int,
        default=DEFAULT_GRADE_JOBS,
        help="programs graded in parallel (default %(default)s)",
    )
    parser.add_argument("--out-dir", type=Path, help="default: the preset's")
    args = parser.parse_args(argv)
    preset = PRESETS[args.preset]
    args.models = args.models or list(preset.models)
    args.efforts = args.efforts or list(preset.efforts)
    args.tasks = args.tasks or list(preset.tasks)
    args.out_dir = args.out_dir or preset.out_dir
    if args.max_worst_usd is None:
        args.max_worst_usd = args.max_usd
    if args.grade_jobs < 1:
        parser.error("--grade-jobs must be at least 1")
    return args


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: Runner | None = None,
    grader: Grader | None = None,
    chars: Callable[[str, Variant], int] | None = None,
    n_conditions: Callable[[str], int] | None = None,
    prices: dict[str, ModelPrice] | None = None,
    caps: AgentCaps | None = None,
) -> int:
    args = parse_args(argv)
    preset = PRESETS[args.preset]
    caps = caps or preset.caps
    try:
        tasks = check_dev_tasks(args.tasks)
    except TaskNotAllowed as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2
    plan = make_plan(args.models, args.efforts, args.variants, tasks, args.seed)

    if chars is None:
        import sim

        plcworld_dir = sim.SimConfig.from_env().plcworld_dir
        cache: dict[tuple[str, str], int] = {}

        def real_chars(task_id: str, variant: Variant) -> int:
            key = (task_id, variant)
            if key not in cache:
                cache[key] = prompt_chars(task_id, variant, caps, plcworld_dir)
            return cache[key]

        chars = real_chars

    est = estimate_plan(plan, chars, caps, prices)
    print(f"Preset: {preset.name}; results in {args.out_dir}")
    print(
        f"Plan: {len(args.models)} models x {len(args.efforts)} efforts x "
        f"{len(args.variants)} variants x {len(tasks)} tasks = {len(plan)} runs, seed {args.seed}"
    )
    print(f"Models: {', '.join(args.models)}; efforts: {', '.join(args.efforts)}")
    print(f"Tasks: {', '.join(tasks)}")
    if "C" in args.variants:
        from agent.core import simulation_available

        no_sim = [t for t in tasks if not simulation_available(t)]
        if no_sim:
            print(
                "C has no simulation on (run anyway, recorded as simulation_available=False): "
                + ", ".join(no_sim)
            )
    print(format_estimate(est, caps))
    if preset.grade_seconds:
        print(format_grading(plan, preset.grade_seconds, args.grade_jobs))
    max_usd = Decimal(str(args.max_usd))
    max_worst = Decimal(str(args.max_worst_usd))
    print(
        f"Spend stop: no new run once recorded spend reaches ${max_usd} "
        f"({gbp(max_usd)}), so at most ${est.spend_bound(max_usd):.2f} "
        f"({gbp(est.spend_bound(max_usd))}) in total."
    )
    if est.unpriced_models:
        print(
            f"Stopped: no price in agent.config.PRICES for {', '.join(est.unpriced_models)}, "
            "so the worst case is unknown.",
            file=sys.stderr,
        )
        return 3
    if est.worst_usd > max_worst:
        print(
            ("Dry run; a real run would stop here: " if args.dry_run else "Stopped: ")
            + f"worst case ${est.worst_usd:.2f} is over --max-worst-usd ${max_worst} "
            "(defaults to --max-usd). Lower the plan or caps, or pass --max-worst-usd to "
            "accept it; the --max-usd spend stop still applies.",
            file=sys.stderr,
        )
        if not args.dry_run:
            return 3
    runs_path = args.out_dir / "runs.jsonl"
    already = sum(attempts_left(p, read_runs(runs_path)) == 0 for p in plan)
    print(f"Already recorded: {already}/{len(plan)} runs in {runs_path}")
    if args.dry_run:
        print("Dry run: nothing was run.")
        return 0

    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    if runner is None:
        from agent.telemetry import configure_logfire

        configure_logfire()
        runner = default_runner(caps, args.out_dir)
    try:
        records = run_plan(plan, runs_path, runner, max_usd)
    except QuotaExhausted as stop:
        print(stop)
        print("Not grading or summarising: the results would be incomplete.")
        return 4
    chosen = chosen_records(plan, records)

    if grader is None:
        from evals.grade_run import grade_record

        grader = grade_record
    grades = grade_all(chosen, args.out_dir / "grades.jsonl", grader, jobs=args.grade_jobs)

    if n_conditions is None:
        from sim.catalog import official_condition_count

        n_conditions = official_condition_count
    counts = {t: n_conditions(t) for t in {r.task_id for r in chosen}}
    title = "Pilot summary" if preset.name == "pilot1" else f"Pilot summary ({preset.name})"
    summary = render_summary(summarize(chosen, grades, counts), caps, title)
    (args.out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Wrote {args.out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
