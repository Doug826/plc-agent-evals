"""Result of one simulator run (grader side)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["ok", "infra_error"]
ConditionKind = Literal["official", "custom"]


class RunResult(BaseModel):
    """One program run against one condition of one PLCWorld task.

    GRADER-SIDE ONLY. This holds the full evaluator verdict, including oracle
    rules, the official condition index and the raw result. The agent must never
    see it unfiltered: anything shown to the agent goes through
    sim.guard.filter_for_agent first.

    `status` is "ok" when the evaluator produced a scoreable verdict (task
    success or failure, including programs that fail to compile), and
    "infra_error" when the run could not be scored (bridge timeout, process
    timeout or crash, malformed scenario, runner failure). For infra_error,
    task_success and safety_violation are None so they are never counted.
    """

    model_config = ConfigDict(frozen=True)

    task_id: str
    condition_kind: ConditionKind
    official_index: int | None = None
    scenario_sha256: str | None = None  # custom conditions: hash of canonical JSON

    status: Status
    infra_reason: str | None = None
    infra_transient: bool | None = None

    task_success: bool | None = None
    safety_violation: bool | None = None
    failure_reason: str | None = None
    failed_rules: list[str] = Field(default_factory=list)
    first_done_scan: int | None = None

    duration_s: float  # wall clock over all attempts
    attempts: int
    evaluator_version: str | None = None
    integration_version: str | None = None
    plcworld_commit: str | None = None
    program_sha256: str
    trace_sha256: str | None = None

    raw: dict[str, Any] | None = None  # the evaluator's full result dict, for the grader
