"""Published ranges per task, written by hand from each task's public prompt.

A rule takes a value and returns None if allowed, or a short message. Messages are
shown to the agent, so they may only say what the public prompt already says.

Paths are scenario keys joined with "/". A list is one value. A field with no rule
is fixed: it must equal the value every official condition shares. A field with no
stated range whose official values differ is kept at the task's own default
(FixedAtDefault, or a derive hook), or listed in UNRESOLVED if it has none.

The rule helpers live in sim/range_rules.py. MAT-E01 and MOT-E03 are here; the other
dev tasks are in sim/ranges_material.py and sim/ranges_motion.py, merged below.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from sim.range_rules import (
    Rule,
    TaskRanges,
    checked_by_consistency,
    each,
    number,
    one_of,
    permutation_of,
    start_scan_kept_at,
)
from sim.ranges_material import MATERIAL, MATERIAL_UNRESOLVED
from sim.ranges_motion import MOTION, MOTION_UNRESOLVED

__all__ = [
    "RANGES",
    "AGENT_NOTES",
    "STUDY_CONVENTIONS",
    "UNRESOLVED",
    "Rule",
    "TaskRanges",
    "checked_by_consistency",
    "each",
    "number",
    "one_of",
    "permutation_of",
]


# MAT-E01: the prompt states "X10 | Start request; one rising edge." and no start time.
# The Start pulse and the metadata field parameters/start_scan are kept at the task's
# own default Start scan (its calibration start_scan), never set by the agent.
_mat_e01_start, _mat_e01_stimulus = start_scan_kept_at(3, request={"D10": 1})


# MOT-E03's prompt: the axis "is already moving in the disclosed direction and speed",
# with an acceleration limit of 6000 mm/s^2. Each field can be in range while the
# combination is impossible (moving away from the limit, or too close to stop).
# The deceleration command D20 is capped at 400000 x0.01 mm/s^2 ("Permitted commands /
# command | [0, 400000]"), so at most 4000 mm/s^2 can be requested. The axis also coasts
# until it can brake: "X10 is maintained from scan 3" at a 10 ms scan, plus one scan for
# the command to take effect, so 40 ms at the initial speed.
_MOT_E03_DECEL = 4000.0
_MOT_E03_COAST_S = 0.04


def _mot_e03_can_stop(scenario: Mapping[str, Any]) -> str | None:
    initial = scenario["initial"]
    s, v, limit = initial["s"], initial["s_velocity"], initial["limit"]
    gap = limit - s
    if v == 0 or gap == 0 or (gap > 0) != (v > 0):
        return "initial/s_velocity must be moving the axis towards initial/limit"
    if abs(gap) <= abs(v) * _MOT_E03_COAST_S + v * v / (2 * _MOT_E03_DECEL):
        return (
            "initial/limit must be far enough ahead to stop: the axis keeps moving "
            "until X10 at scan 3, and the deceleration command is at most 4000 mm/s^2"
        )
    return None


RANGES: dict[str, TaskRanges] = {
    "MOT-E03": TaskRanges(
        rules={
            "initial/s": number(-450, 450, integer=True),
            "initial/s_velocity": number(-650, 800, integer=True),
            "initial/limit": number(-260, 250, integer=True),
        },
        consistency=_mot_e03_can_stop,
    ),
    "MAT-E01": TaskRanges(
        rules={
            "parameters/parent_parameters/grip_seconds": number(0.10, 0.20),
            # Start time: no stated range (PLCWorld authors, 15 Dec: a review field,
            # keep fixed; start_scan is metadata only). Both are derived, not settable.
            "parameters/start_scan": checked_by_consistency,
            # prompt: "D10 | One product; D10=1" (io.D10), then the Start pulse.
            "stimulus": checked_by_consistency,
        },
        consistency=_mat_e01_start,
        derive=_mat_e01_stimulus,
    ),
}
RANGES.update(MATERIAL)
RANGES.update(MOTION)

# Fields that vary between a task's official conditions, whose range the public
# prompt does not state, and that cannot be kept fixed at a defensible value
# (decision of 10 Dec: fields with no stated range stay fixed, at the value all
# official conditions share or at the task's own default): {task_id: [paths]}.
# Variant C must not offer these tasks until Doug decides each field.
UNRESOLVED: dict[str, list[str]] = {**MATERIAL_UNRESOLVED, **MOTION_UNRESOLVED}


# Values that are not in PLCWorld's public specification but were added for this
# study, so a published copy of these rules can tell them apart from the original
# published constraints (the PLCWorld authors' condition for publishing, 21 Dec 2026).
# Besides these, every field kept at the task's default (TaskRanges.kept_fixed()) and
# every fixed Start scan is also a study convention: the public spec gives it no range.
# {task_id: {path: source}}.
_AUTHORS_21_DEC = "suggested by the PLCWorld authors, 21 Dec 2026"
_MOTION_START_MS = "fixed at 30 ms, the commonest official value; not from the authors (to ask)"
STUDY_CONVENTIONS: dict[str, dict[str, str]] = {
    "MAT-H01": {
        "parameters/a_release_s": _AUTHORS_21_DEC,
        "parameters/exit_ready_s": _AUTHORS_21_DEC,
    },
    "MAT-M15": {"stimulus": _AUTHORS_21_DEC + " (Start pulse at scan 5)"},
    **{
        task: {"jobs": _AUTHORS_21_DEC + " (1 to 4 requests; both lanes if more than one)"}
        for task in ("MOT-H01", "MOT-H02", "MOT-H04", "MOT-H07", "MOT-H09", "MOT-H11")
    },
    **{
        task: {
            "past_module_count": _AUTHORS_21_DEC + " (fixed at 1)",
            "start_ms": _MOTION_START_MS,
        }
        for task in ("MOT-M07", "MOT-M11", "MOT-M13", "MOT-M16", "MOT-M19")
    },
}


# What the agent is told about the study conventions it must follow, since the task
# specification it sees does not state them (shown in the simulate tool's description).
# Only the conventions themselves: nothing from official conditions or the grader.
_JOBS_NOTE = "jobs: 1 to 4 requests; with two or more, use both lanes 0 and 1."
AGENT_NOTES: dict[str, str] = {
    "MAT-H01": (
        "parameters/a_release_s must be one of 0, 1, 2, 3, 4, 5 (s); "
        "parameters/exit_ready_s must be one of 0, 10, 30, 60, 85 (s)."
    ),
    "MAT-M15": "The Start pulse is fixed at scan 5 and added for you.",
    **{
        task: "start_ms and past_module_count are fixed and filled in for you."
        for task in ("MOT-M07", "MOT-M11", "MOT-M13", "MOT-M16", "MOT-M19")
    },
    **{
        task: _JOBS_NOTE
        for task in ("MOT-H01", "MOT-H02", "MOT-H04", "MOT-H07", "MOT-H09", "MOT-H11")
    },
}


def _not_available(scenario: Mapping[str, Any]) -> str | None:
    return "custom conditions are not available for this task yet"


# Fail closed on every unresolved task. Where the unresolved field is in every
# official condition, check_condition already refuses (missing field, or a varying
# field without a rule). Where it is optional, the condition would otherwise run
# silently on the task's default, so reject it here. (No task is unresolved since
# the PLCWorld authors' answers of 21 Dec; the mechanism stays for later tasks.)
# The task's own consistency check comes back when it leaves UNRESOLVED.
for _task_id in UNRESOLVED:
    RANGES[_task_id] = replace(RANGES[_task_id], consistency=_not_available)
