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


# The guard's own wording for a fixed field: it never says what the fixed value is.
FIXED = "is fixed for this task and cannot be changed"


class FixedAtDefault:
    """Rule for an optional field kept fixed at the task's own default.

    For a field that has no stated range (the PLCWorld authors' "review" fields, kept
    fixed pending clarification) and is absent from most official conditions, so the
    task's built-in default applies. build_condition leaves it out (its official
    values differ), so the default is what every custom condition runs with. If the
    field is present, only values listed here as equal to that default are allowed.
    Never settable by the agent.
    """

    def __init__(self, *same_as_default: Any) -> None:
        self._allowed = frozenset(json.dumps(v, sort_keys=True) for v in same_as_default)

    def __call__(self, value: Any) -> str | None:
        return None if json.dumps(value, sort_keys=True) in self._allowed else FIXED


@dataclass(frozen=True)
class TaskRanges:
    rules: Mapping[str, Rule]
    # Whole-scenario check for fields that must agree with each other.
    consistency: Consistency | None = None
    # Fills fields that follow from the agent's values (marked checked_by_consistency),
    # so the agent never has to write them. Edits the scenario in place.
    derive: Derive | None = None

    def settable(self) -> list[str]:
        """The paths the agent sets itself: every rule except derived and fixed fields."""
        return sorted(
            p
            for p, r in self.rules.items()
            if r is not checked_by_consistency and not isinstance(r, FixedAtDefault)
        )

    def kept_fixed(self) -> list[str]:
        """Optional fields kept at the task's default (FixedAtDefault rules)."""
        return sorted(p for p, r in self.rules.items() if isinstance(r, FixedAtDefault))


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
    """A {register: value} object with exactly these registers, each within its rule.

    The rule carries the register names as its `registers` attribute, for the
    stimulus example in the simulate tool's description."""
    message = "must set exactly: " + ", ".join(rules)

    def rule(value: Any) -> str | None:
        if not isinstance(value, dict) or set(value) != set(rules):
            return message
        for name, check in rules.items():
            problem = check(value[name])
            if problem:
                return f"{name} {problem}"
        return None

    setattr(rule, "registers", tuple(rules))  # noqa: B010 (closures take no annotations)
    return rule


def stimulus_example(rule: Rule) -> str | None:
    """The stimulus shape for the simulate tool's description, or None if `rule` is
    not a request_stimulus rule."""
    example = getattr(rule, "example", None)
    return example if isinstance(example, str) else None


# Stimulus for the material tasks: request words at scan 0, then one Start pulse on
# X10 (X10=1, then X10=0 one scan later). The agent sets only the request words, as
# [{"scan": 0, "set": {...}}]; derive appends the Start pulse.
#
# The Start scan is never settable. Where every official condition shares it, it is
# that fixed value. Where it differs, it is the task's own default: per the PLCWorld
# authors (15 Dec), Start is the X10 rising edge in stimulus, its timing has no stated
# range (a "review" field: keep fixed), and parameters/start_scan is metadata only.


def start_pulse(start: int) -> list[dict[str, Any]]:
    return [{"scan": start, "set": {"X10": 1}}, {"scan": start + 1, "set": {"X10": 0}}]


def request_stimulus(request: Rule, *, start: int) -> Rule:
    """Rule for the whole stimulus list, after derive has added the Start pulse.

    The rule carries `example`, the shape with this task's request registers, which
    the simulate tool's description and the rejection message both show."""
    registers = getattr(request, "registers", ())
    shape = "{" + ", ".join(f'"{r}": <value>' for r in registers) + "}" if registers else "{...}"
    example = f'[{{"scan": 0, "set": {shape}}}]'
    message = f"must be a list with one entry, {example}; the Start pulse is added for you"

    def rule(value: Any) -> str | None:
        if not isinstance(value, list) or len(value) != 3:
            return message
        first = value[0]
        if not isinstance(first, dict) or set(first) != {"scan", "set"}:
            return message
        if isinstance(first["scan"], bool) or first["scan"] != 0:
            return message
        problem = request(first["set"])
        if problem:
            return "scan 0 " + problem
        if value[1:] != start_pulse(start):
            return message
        return None

    setattr(rule, "example", example)  # noqa: B010
    return rule


def add_start_pulse(start: int) -> Derive:
    """Derive hook: append the Start pulse to the agent's request words."""

    def derive(scenario: dict[str, Any]) -> None:
        stimulus = scenario.get("stimulus")
        if isinstance(stimulus, list) and len(stimulus) == 1:
            scenario["stimulus"] = [*stimulus, *start_pulse(start)]

    return derive


def start_scan_kept_at(
    start: int, *, request: Mapping[str, Any] | None = None
) -> tuple[Consistency, Derive]:
    """(consistency, derive) for a task whose parameters/start_scan is metadata only.

    Both parameters/start_scan and the Start pulse are kept at `start` (mark both
    paths checked_by_consistency). With `request`, the request words are fixed too
    (stated in the prompt) and the whole stimulus is derived; without it, the agent
    sets the request words and the stimulus rule must be request_stimulus(..., start).
    """
    pulse = add_start_pulse(start)

    def consistency(scenario: Mapping[str, Any]) -> str | None:
        value = scenario["parameters"]["start_scan"]
        if isinstance(value, bool) or not isinstance(value, int) or value != start:
            return "parameters/start_scan " + FIXED
        if request is not None:
            if scenario["stimulus"] != [{"scan": 0, "set": dict(request)}, *start_pulse(start)]:
                return "stimulus " + FIXED
        return None

    def derive(scenario: dict[str, Any]) -> None:
        parameters = scenario.setdefault("parameters", {})
        if isinstance(parameters, dict):
            parameters["start_scan"] = start
        if request is not None:
            scenario["stimulus"] = [{"scan": 0, "set": dict(request)}, *start_pulse(start)]
        else:
            pulse(scenario)

    return consistency, derive


# Request lists (the hard motion tasks' "jobs"). The agent writes each request's
# ranged fields; derive puts each lane's requests in order of arrival_ms (keeping the
# slots each lane occupies), numbers the requests (id 1, 2, ...) and adds the fields
# with no stated range at their fixed value (e.g. "record": null), overwriting any
# given.

_MAX_DINT = 2**31 - 1


def request_list(
    fields: Mapping[str, Rule],
    *,
    min_requests: int,
    max_requests: int,
    fixed: Mapping[str, Any],
    both_lanes: bool = False,
) -> Rule:
    """Rule for a list of request objects, checked after derive.

    Each request has exactly id, `fields` and `fixed`. ids must be distinct whole
    numbers from 1 (any such ids, so that an official condition is accepted as it
    stands); derive replaces them. With both_lanes, a list of two or more requests
    must use both lanes 0 and 1.
    """
    keys = {"id", *fields, *fixed}
    added = ", ".join(["id", *fixed])
    shape = (
        f"must be a list of {min_requests} to {max_requests} requests, each an object "
        f"with exactly {', '.join(fields)} ({added} added for you)"
    )
    fixed_text = {k: json.dumps(v, sort_keys=True) for k, v in fixed.items()}

    def rule(value: Any) -> str | None:
        if not isinstance(value, list) or not min_requests <= len(value) <= max_requests:
            return shape
        ids: set[int] = set()
        for entry in value:
            if not isinstance(entry, dict) or set(entry) != keys:
                return shape
            for name, check in fields.items():
                problem = check(entry[name])
                if problem:
                    return f"each request's {name} {problem}"
            for name, text in fixed_text.items():
                if json.dumps(entry[name], sort_keys=True) != text:
                    return f"each request's {name} {FIXED}"
            request_id = entry["id"]
            if (
                isinstance(request_id, bool)
                or not isinstance(request_id, int)
                or not 1 <= request_id <= _MAX_DINT
                or request_id in ids
            ):
                return shape
            ids.add(request_id)
        if both_lanes and len(value) > 1 and {e["lane"] for e in value} != {0, 1}:
            return "with two or more requests, must include both lanes 0 and 1"
        return None

    return rule


def _arrival_key(entry: Any) -> float:
    arrival: Any = entry.get("arrival_ms") if isinstance(entry, dict) else None
    return float(arrival) if _is_number(arrival) else math.inf


def number_requests(path: str, fixed: Mapping[str, Any]) -> Derive:
    """Derive hook for request_list: each lane in arrival order, ids 1, 2, ... and the
    fixed fields. The plant takes a lane's requests one at a time in list order, so
    sorting makes arrival_ms mean what it says whatever order the agent wrote."""

    def derive(scenario: dict[str, Any]) -> None:
        requests = scenario.get(path)
        if not isinstance(requests, list):
            return
        lanes: dict[str, list[int]] = {}
        for index, entry in enumerate(requests):
            lane = entry.get("lane") if isinstance(entry, dict) else None
            lanes.setdefault(json.dumps(lane, sort_keys=True), []).append(index)
        ordered = list(requests)
        for slots in lanes.values():
            for slot, entry in zip(
                slots, sorted((requests[i] for i in slots), key=_arrival_key), strict=True
            ):
                ordered[slot] = entry
        scenario[path] = [
            {
                "id": number,
                **{k: v for k, v in entry.items() if k != "id" and k not in fixed},
                **fixed,
            }
            if isinstance(entry, dict)
            else entry
            for number, entry in enumerate(ordered, start=1)
        ]

    return derive


def kept_at(**values: Any) -> tuple[Consistency, Derive]:
    """(consistency, derive) for top-level fields kept at a fixed value.

    For a field with no stated range that the task needs a value for (no default):
    derive writes the value, consistency rejects anything else. Mark each path
    checked_by_consistency so the agent never sets it.
    """
    texts = {k: json.dumps(v, sort_keys=True) for k, v in values.items()}

    def consistency(scenario: Mapping[str, Any]) -> str | None:
        for name, text in texts.items():
            if json.dumps(scenario.get(name), sort_keys=True) != text:
                return f"{name} {FIXED}"
        return None

    def derive(scenario: dict[str, Any]) -> None:
        scenario.update({k: json.loads(t) for k, t in texts.items()})

    return consistency, derive
