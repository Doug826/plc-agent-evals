"""Hidden-condition guard for the agent's simulate tool. Doug writes both functions.

sim.run() is the grader-side runner and does not call the guard. The future
simulate tool must call check_condition() before sim.run() and filter_for_agent()
on what comes back, and must never hand the agent a RunResult or its raw dict.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sim.models import RunResult


def check_condition(task_id: str, scenario: Mapping[str, Any]) -> None:
    """Reject a scenario the agent may not run. TO BE WRITTEN BY DOUG.

    Raise on any violation; return None when the scenario is allowed. Findings so
    far that this must cover:

    - Custom conditions only. Never accept an official condition index, an official
      scenario ID, or anything that selects an official (hidden) condition.
    - Values must lie inside the task's published ranges. PLCWorld gives the ranges
      in prose only, so this needs a per-task check (a table written by hand per task).
    - Every key an official scenario of this task has must be present. A missing key
      (e.g. start_ms on the priority backend) crashes the run as a non-transient
      infrastructure error (metric_eligible false / KeyError).
    - Give the scenario a neutral id before running, because results copy the
      scenario id back (e.g. the "scenario" field on motion and priority results).
    """
    raise NotImplementedError(
        "check_condition is Doug's to write (CLAUDE.md: Parts Doug writes himself)"
    )


def filter_for_agent(result: RunResult) -> dict[str, Any]:
    """Return only what the agent may see from a run. TO BE WRITTEN BY DOUG.

    Requirements from today's findings:

    - Drop scenario_index and elapsed_seconds, and anything else that reveals the
      condition was custom or which official condition it matches.
    - Drop trace_sha256, frames, final_state and events: these identify an exact
      copy of an official condition.
    - Never return oracle rules (oracle_rules, failed rule IDs) or verdict evidence
      (raw_check, primary_verdict). Decide deliberately how much of failure_reason
      and failure_types the agent gets.
    - Never return infra details that leak evaluator internals; report an
      infra_error to the agent as a plain "could not run, try again" at most.
    - Build the output from an allow-list of fields, not by deleting from raw.
    """
    raise NotImplementedError(
        "filter_for_agent is Doug's to write (CLAUDE.md: Parts Doug writes himself)"
    )
