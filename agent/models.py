"""Typed final answer and the run record written for every (variant, task, run)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RunStatus = Literal[
    "ok",  # a typed final answer came back
    "cap_exceeded",  # a request or token cap stopped the run
    "output_error",  # the model's final answer did not validate
    "check_unavailable",  # the check_program gate could not run (infrastructure)
    "model_error",  # the provider call failed
]


class FinalAnswer(BaseModel):
    """What the agent returns."""

    program: str = Field(description="The complete ST PROGRAM Main as plain source.")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions made where the specification left a choice open.",
    )
    known_limits: list[str] = Field(
        default_factory=list,
        description="Situations the program is known not to handle.",
    )
    tested_conditions: list[str] = Field(
        default_factory=list,
        description="Leave empty (used by a later variant).",
    )


class CheckCall(BaseModel):
    """One check_program call (B). Holds counts only, never the gate's raw output."""

    model_config = ConfigDict(frozen=True)

    program_sha256: str
    ran: bool  # False when refused because the repair cap was used up
    is_repair: bool  # made after a check that found errors
    ok: bool | None = None
    n_issues: int | None = None


class RunRecord(BaseModel):
    """One agent run. Grading on official conditions is a separate step (evals.grade_run)."""

    # agent-run/3 adds the final-check fields; agent-run/2 records (pilot 1) still load.
    schema_version: Literal["agent-run/2", "agent-run/3"] = "agent-run/3"
    run_id: str
    created_utc: str

    git_commit: str | None
    git_dirty: bool | None
    dataset_version: str
    plcworld_inputs_version: str

    variant: Literal["A", "B"]
    task_id: str
    model: str  # the config string as given, e.g. "openai:<id>"
    model_ids: list[str]  # model names the provider reported on its responses
    prompt_version: str
    prompt_hash: str
    system_sha256: str
    user_sha256: str
    seed: int | None
    temperature: float | None
    effort: Literal["low", "medium", "high"] | None = None  # reasoning effort asked for
    effort_sent: str | None = None  # what the effort became on the wire, or None if not sent
    settings_warnings: list[str]  # e.g. a provider that ignores seed, or an effort not sent
    caps: dict[str, Any]

    status: RunStatus
    error: str | None = None
    turns: int  # model requests made
    tool_calls: int
    checks: list[CheckCall] = Field(default_factory=list)
    repairs: int = 0
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cache_read_tokens: int = 0  # included in input_tokens
    cache_write_tokens: int = 0  # included in input_tokens
    reasoning_tokens: int = 0  # included in output_tokens (billed as output)
    usage_reported: bool
    cost_usd: Decimal | None  # list price in USD (agent.config.PRICES); None if not priced
    duration_s: float

    final: FinalAnswer | None
    final_program_sha256: str | None
    final_from_last_check: bool  # B hit a cap: program taken from its last checked code
    final_matches_passing_check: bool | None  # B: final program is one that passed a check
    final_check_calls: int = 0  # B: final answers run through the gate
    final_check_failures: int = 0  # B: of those, how many failed
    final_repair_turns: int = 0  # B: failed final checks sent back for a repair
    # B: the recorded final program passed the gate (in the final check or an identical
    # check_program call); False if it failed or a cap stopped the run before it passed.
    final_check_passed: bool | None = None


class ConditionGrade(BaseModel):
    """Grader-side result of the final program on one official condition."""

    official_index: int
    status: Literal["ok", "infra_error"]
    U: bool | None  # task success
    V: bool | None  # safety violation
    failure_reason: str | None = None
    infra_reason: str | None = None
    duration_s: float


class GradeRecord(BaseModel):
    schema_version: Literal["agent-grade/1"] = "agent-grade/1"
    run_id: str
    task_id: str
    variant: Literal["A", "B"]
    model: str
    seed: int | None
    prompt_hash: str
    dataset_version: str
    final_program_sha256: str | None
    plcworld_commit: str | None
    git_commit: str | None
    graded_utc: str
    conditions: list[ConditionGrade]
