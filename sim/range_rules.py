"""Rule helpers and TaskRanges, shared by sim/ranges.py and the per-family files.

A rule takes a value and returns None if allowed, or a short message. Messages are
shown to the agent, so they may only say what the public prompt already says.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Rule = Callable[[Any], str | None]
Consistency = Callable[[Mapping[str, Any]], str | None]
Derive = Callable[[dict[str, Any]], None]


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
    consistency: Consistency | None = None
    # Fills fields that follow from the agent's values (marked checked_by_consistency),
    # so the agent never has to write them. Edits the scenario in place.
    derive: Derive | None = None

    def settable(self) -> list[str]:
        """The paths the agent sets itself: every rule except derived fields."""
        return sorted(p for p, r in self.rules.items() if r is not checked_by_consistency)


# ---------- helpers added for the dev tasks beyond MAT-E01 / MOT-E03 ----------


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def _same_numbers(value: Any, wanted: float | Sequence[float]) -> bool:
    """Numeric equality, so 250 and 250.0 match (one_of compares JSON text)."""
    if isinstance(wanted, int | float):
        return _is_number(value) and value == wanted
    return (
        isinstance(value, list)
        and len(value) == len(wanted)
        and all(_is_number(v) and v == w for v, w in zip(value, wanted, strict=True))
    )


def number_in(*allowed: float | Sequence[float]) -> Rule:
    """A number (or a list of numbers) equal to one of the listed values."""
    message = "must be one of: " + "; ".join(json.dumps(a) for a in allowed)

    def rule(value: Any) -> str | None:
        return None if any(_same_numbers(value, a) for a in allowed) else message

    return rule


def numbers_reordered(values: Sequence[float]) -> Rule:
    """A list of numbers that is a reordering of `values`, compared numerically."""
    wanted = sorted(values)
    message = "must be a reordering of " + json.dumps(list(values))

    def rule(value: Any) -> str | None:
        if not isinstance(value, list) or not all(_is_number(v) for v in value):
            return message
        return None if sorted(value) == wanted else message

    return rule


def words(**rules: Rule) -> Rule:
    """A {register: value} object with exactly these registers, each within its rule."""
    message = "must set exactly: " + ", ".join(rules)

    def rule(value: Any) -> str | None:
        if not isinstance(value, dict) or set(value) != set(rules):
            return message
        for name, check in rules.items():
            problem = check(value[name])
            if problem:
                return f"{name} {problem}"
        return None

    return rule


# Stimulus for the material tasks: request words at scan 0, then one Start pulse on
# X10 (X10=1, then X10=0 one scan later). The agent sets only the request words, as
# [{"scan": 0, "set": {...}}]; derive appends the Start pulse.


def start_pulse(start: int) -> list[dict[str, Any]]:
    return [{"scan": start, "set": {"X10": 1}}, {"scan": start + 1, "set": {"X10": 0}}]


def request_stimulus(request: Rule, *, start: int | None) -> Rule:
    """Rule for the whole stimulus list, after derive has added the Start pulse.

    start=None: the Start scan is a separate parameter, so the task's consistency
    check compares the pulse with it.
    """
    message = 'must be [{"scan": 0, "set": {request words}}]; the Start pulse is added for you'

    def rule(value: Any) -> str | None:
        if not isinstance(value, list) or len(value) != 3:
            return message
        first = value[0]
        if not isinstance(first, dict) or set(first) != {"scan", "set"} or first["scan"] != 0:
            return message
        if isinstance(first["scan"], bool):
            return message
        problem = request(first["set"])
        if problem:
            return "scan 0 " + problem
        pulse_start = start
        if pulse_start is None:
            second = value[1]
            pulse_start = second.get("scan") if isinstance(second, dict) else None
            if isinstance(pulse_start, bool) or not isinstance(pulse_start, int):
                return message
        if value[1:] != start_pulse(pulse_start):
            return message
        return None

    return rule


def add_start_pulse(start: int | None) -> Derive:
    """Derive hook: append the Start pulse to the agent's request words.

    start=None reads parameters/start_scan; if that is missing (not yet settable),
    the stimulus is left as given and check_condition rejects it.
    """

    def derive(scenario: dict[str, Any]) -> None:
        stimulus = scenario.get("stimulus")
        pulse_start = start
        if pulse_start is None:
            parameters = scenario.get("parameters")
            pulse_start = parameters.get("start_scan") if isinstance(parameters, dict) else None
        if isinstance(pulse_start, bool) or not isinstance(pulse_start, int):
            return
        if isinstance(stimulus, list) and len(stimulus) == 1:
            scenario["stimulus"] = [*stimulus, *start_pulse(pulse_start)]

    return derive


def pulse_at_start_scan(scenario: Mapping[str, Any]) -> str | None:
    """Consistency: the Start pulse must sit at parameters/start_scan."""
    start = scenario["parameters"]["start_scan"]
    if scenario["stimulus"][1:] != start_pulse(start):
        return "stimulus Start pulse must be at parameters/start_scan"
    return None


def fixed_request_from_start_scan(request: Mapping[str, Any]) -> tuple[Consistency, Derive]:
    """(consistency, derive) for a stimulus fully set by parameters/start_scan, with
    fixed request words stated in the prompt (as MAT-E01 does by hand)."""

    def expected(start: int) -> list[dict[str, Any]]:
        return [{"scan": 0, "set": dict(request)}, *start_pulse(start)]

    def consistency(scenario: Mapping[str, Any]) -> str | None:
        if scenario["stimulus"] != expected(scenario["parameters"]["start_scan"]):
            words_text = ", ".join(f"{k}={v}" for k, v in request.items())
            return (
                f"stimulus must set {words_text} at scan 0, then X10=1 at "
                "parameters/start_scan and X10=0 one scan later"
            )
        return None

    def derive(scenario: dict[str, Any]) -> None:
        start = scenario.get("parameters", {}).get("start_scan")
        if isinstance(start, int) and not isinstance(start, bool):
            scenario["stimulus"] = expected(start)

    return consistency, derive
