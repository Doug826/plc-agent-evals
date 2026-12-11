"""Published ranges per task, written by hand from each task's public prompt.

A rule takes a value and returns None if allowed, or a short message. Messages are
shown to the agent, so they may only say what the public prompt already says.

Paths are scenario keys joined with "/". A list is one value. A field with no rule
is fixed: it must equal the value every official condition shares.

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
)
from sim.ranges_material import MATERIAL, MATERIAL_UNRESOLVED
from sim.ranges_motion import MOTION, MOTION_UNRESOLVED

__all__ = [
    "RANGES",
    "UNRESOLVED",
    "Rule",
    "TaskRanges",
    "checked_by_consistency",
    "each",
    "number",
    "one_of",
    "permutation_of",
]


def _mat_e01_start_agrees(scenario: Mapping[str, Any]) -> str | None:
    # The scenario states the start scan twice (parameter and stimulus).
    start = scenario["parameters"]["start_scan"]
    expected = [
        {"scan": 0, "set": {"D10": 1}},
        {"scan": start, "set": {"X10": 1}},
        {"scan": start + 1, "set": {"X10": 0}},
    ]
    if scenario["stimulus"] != expected:
        return (
            "stimulus must set D10=1 at scan 0, then X10=1 at parameters/start_scan "
            "and X10=0 one scan later"
        )
    return None


def _mat_e01_stimulus(scenario: dict[str, Any]) -> None:
    start = scenario["parameters"]["start_scan"]
    scenario["stimulus"] = [
        {"scan": 0, "set": {"D10": 1}},
        {"scan": start, "set": {"X10": 1}},
        {"scan": start + 1, "set": {"X10": 0}},
    ]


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
            # The prompt gives no range for the start time: 1 to 100 is a placeholder.
            "parameters/start_scan": number(1, 100, integer=True),
            "stimulus": checked_by_consistency,
        },
        consistency=_mat_e01_start_agrees,
        derive=_mat_e01_stimulus,
    ),
}
RANGES.update(MATERIAL)
RANGES.update(MOTION)

# Fields that vary between a task's official conditions but whose range the public
# prompt does not state: {task_id: [paths]}. Variant C must not offer these tasks
# until Doug decides each field.
UNRESOLVED: dict[str, list[str]] = {**MATERIAL_UNRESOLVED, **MOTION_UNRESOLVED}


def _not_available(scenario: Mapping[str, Any]) -> str | None:
    return "custom conditions are not available for this task yet"


# Fail closed on every unresolved task. Where the unresolved field is in every
# official condition, check_condition already refuses (missing field, or a varying
# field without a rule). Where it is optional (MAT-H01, H02, H05, H06, H07), the
# condition would otherwise run silently on the task's default, so reject it here.
# The task's own consistency check comes back when it leaves UNRESOLVED.
for _task_id in UNRESOLVED:
    RANGES[_task_id] = replace(RANGES[_task_id], consistency=_not_available)
