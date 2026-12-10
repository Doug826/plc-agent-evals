"""Published ranges per task, written by hand from each task's public prompt.

A rule takes a value and returns None if allowed, or a short message. Messages are
shown to the agent, so they may only say what the public prompt already says.

Paths are scenario keys joined with "/". A list is one value. A field with no rule
is fixed: it must equal the value every official condition shares.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Rule = Callable[[Any], str | None]


def number(lo: float, hi: float, *, integer: bool = False) -> Rule:
    kind = "a whole number" if integer else "a number"
    message = f"must be {kind} from {lo} to {hi}"

    def rule(value: Any) -> str | None:
        if isinstance(value, bool) or not isinstance(value, int | float):
            return message
        if integer and not isinstance(value, int):
            return message
        if not math.isfinite(value) or not lo <= value <= hi:
            return message
        return None

    return rule


def one_of(*allowed: Any) -> Rule:
    texts = {json.dumps(a, sort_keys=True) for a in allowed}
    message = "must be one of: " + "; ".join(json.dumps(a) for a in allowed)

    def rule(value: Any) -> str | None:
        return None if json.dumps(value, sort_keys=True) in texts else message

    return rule


def each(item: Rule, *, length: int | None = None) -> Rule:
    def rule(value: Any) -> str | None:
        if not isinstance(value, list):
            return "must be a list"
        if length is not None and len(value) != length:
            return f"must have exactly {length} elements"
        for element in value:
            problem = item(element)
            if problem:
                return "each element " + problem
        return None

    return rule


def permutation_of(values: Sequence[Any]) -> Rule:
    wanted = sorted(json.dumps(v, sort_keys=True) for v in values)
    message = "must be a reordering of " + json.dumps(list(values))

    def rule(value: Any) -> str | None:
        if not isinstance(value, list):
            return message
        got = sorted(json.dumps(v, sort_keys=True) for v in value)
        return None if got == wanted else message

    return rule


def checked_by_consistency(value: Any) -> str | None:
    """Marks a field that the task's `consistency` function checks instead."""
    return None


@dataclass(frozen=True)
class TaskRanges:
    rules: Mapping[str, Rule]
    # Whole-scenario check for fields that must agree with each other.
    consistency: Callable[[Mapping[str, Any]], str | None] | None = None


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


RANGES: dict[str, TaskRanges] = {
    "MOT-E03": TaskRanges(
        rules={
            "initial/s": number(-450, 450, integer=True),
            "initial/s_velocity": number(-650, 800, integer=True),
            "initial/limit": number(-260, 250, integer=True),
        }
    ),
    "MAT-E01": TaskRanges(
        rules={
            "parameters/parent_parameters/grip_seconds": number(0.10, 0.20),
            # The prompt gives no range for the start time: 1 to 100 is a placeholder.
            "parameters/start_scan": number(1, 100, integer=True),
            "stimulus": checked_by_consistency,
        },
        consistency=_mat_e01_start_agrees,
    ),
}
