"""Result of one simulator run (grader side)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["ok", "infra_error"]
ConditionKind = Literal["official", "custom"]


class SignalSummary(BaseModel):
    """What one public I/O address did during a custom run (scans count from 0).

    "On" means non-zero (TRUE for BOOL). The value before the first scan counts as 0, so
    first_on == 0 means the address was already on in the first scan.
    """

    model_config = ConfigDict(frozen=True)

    first_on: int | None  # first scan it was on
    first_off: int | None  # first scan it was back to 0 after first_on
    changes: int  # scans in which its value changed
    last_change: int | None = None  # last scan in which its value changed
    final: int | float | None  # value after the last scan


class IOSummary(BaseModel):
    """Per-address summary of one custom run, made by sim/_runner.py from the frames.

    Only addresses from the task's public I/O table are summarised (sim.wrapper sends
    that list), and only for custom conditions on the common backend. Values come from
    the PLC memory after each scan; public addresses the task's binding does not
    connect, so the run never records, are listed in `unobserved`.
    """

    model_config = ConfigDict(frozen=True)

    scans: int  # scans executed
    signals: dict[str, SignalSummary]  # address -> summary, in public I/O order
    unobserved: list[str] = Field(default_factory=list)  # public, never recorded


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
    # Custom conditions only. Evaluator problem kind -> first scan it reports for it
    # (material checkers only); the guard shows a scan only for public problem names.
    problem_scans: dict[str, int] = Field(default_factory=dict)
    io_summary: IOSummary | None = None  # custom conditions only (see IOSummary)

    duration_s: float  # wall clock over all attempts
    attempts: int
    evaluator_version: str | None = None
    integration_version: str | None = None
    plcworld_commit: str | None = None
    program_sha256: str
    trace_sha256: str | None = None

    raw: dict[str, Any] | None = None  # the evaluator's full result dict, for the grader
