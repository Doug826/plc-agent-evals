"""Hidden-condition guard for the agent's simulate tool.

The simulate tool must do exactly this, and never hand the agent a RunResult:

    scenario = build_condition(task_id, agent_values)   # raises ConditionRejected
    check_condition(task_id, scenario)                  # raises ConditionRejected
    result = sim.run(task_id, scenario, program)
    return filter_for_agent(result)

filter_for_agent shows pass/fail, public problem names and, for runs of the agent's
own condition, a short I/O event summary built only from addresses in the task's
public I/O table (see _events).

The agent sends only the values it may set (RANGES[task].settable()), as
{"path/to/field": value}. build_condition fills every other field from the values
all official conditions share, so the agent never needs, or sees, a template.

An exact copy of an official condition is accepted like any other in-range
condition (rejecting it would tell the agent it had found one), unless it differs in
a field kept fixed (no stated range). The agent cannot write such a field through
build_condition, so that rejection never reaches it.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agent.public_inputs import completion_flag, load_public_io
from sim.config import SimConfig
from sim.models import RunResult
from sim.ranges import RANGES

# Results copy the scenario id back (the "scenario" field on motion and priority
# results), so every custom condition runs under this one.
NEUTRAL_ID = "agent_condition"


class GuardError(Exception):
    pass


class ConditionRejected(GuardError):
    """The agent's condition is not allowed. The message is safe to show the agent."""


class GuardSetupError(GuardError):
    """The guard cannot do its job. Not the agent's fault: never show it the message,
    and do not count the call against its attempt cap."""


def with_neutral_id(scenario: Mapping[str, Any]) -> dict[str, Any]:
    return {**scenario, "id": NEUTRAL_ID}


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=256)
def _official_scenarios(plcworld_dir: Path, task_id: str) -> tuple[dict[str, Any], ...]:
    ev = plcworld_dir / "evaluator"
    try:
        rows = {r["id"]: r for r in _read(ev / "manifest.json")["tasks"]}
        row = rows[task_id]
        if row["backend"] == "common":
            task = {r["id"]: r for r in _read(ev / "common" / "manifest.json")["tasks"]}[task_id]
            package = task.get("legacy_package", task["package"])
            task_dir = ev / "common" / "groups" / task["group"] / "runtime" / package
            scenarios = [
                _read(task_dir / rel) for rel in _read(task_dir / "task.json")["scenarios"]
            ]
        elif row["backend"] == "priority":
            path = ev / "priority" / "runtime" / "engine" / "tasks" / task_id / "scenarios.json"
            scenarios = _read(path)
        elif row["backend"] == "motion":
            motion = {r["id"]: r for r in _read(ev / "motion" / "manifest.json")["tasks"]}
            scenarios = _read(ev / "motion" / motion[task_id]["package"] / "scenarios.json")
        else:
            raise GuardSetupError(f"{task_id}: unsupported backend {row['backend']!r}")
    except (OSError, KeyError, ValueError) as exc:
        raise GuardSetupError(
            f"{task_id}: cannot read official scenarios: {type(exc).__name__}: {exc}"
        ) from exc
    if len(scenarios) != int(row["conditions"]) or not scenarios:
        raise GuardSetupError(f"{task_id}: scenario count does not match the manifest")
    return tuple(scenarios)


def _walk(scenario: Mapping[str, Any]) -> tuple[dict[str, Any], set[str]]:
    """Flatten to (leaves, containers), paths joined with "/". Lists are leaves."""
    leaves: dict[str, Any] = {}
    containers: set[str] = set()

    def visit(value: Any, path: str) -> None:
        if isinstance(value, dict):
            if path:
                containers.add(path)
            for key, child in value.items():
                if not isinstance(key, str) or "/" in key or not key:
                    raise ConditionRejected("field names must be plain text without '/'")
                visit(child, f"{path}/{key}" if path else key)
        else:
            leaves[path] = value

    visit(scenario, "")
    return leaves, containers


def _text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


_VARIES = object()


@functools.lru_cache(maxsize=256)
def _shape(
    plcworld_dir: Path, task_id: str
) -> tuple[frozenset[str], frozenset[str], dict[str, Any]]:
    """(required, known, fixed) from the official scenarios.

    required: paths every official has (a missing one can crash the run).
    fixed: leaf path -> the one value all officials share, or _VARIES.
    """
    walked = [_walk(s) for s in _official_scenarios(plcworld_dir, task_id)]
    path_sets = [set(leaves) | containers for leaves, containers in walked]
    required = frozenset(set.intersection(*path_sets))
    known = frozenset(set.union(*path_sets))
    fixed: dict[str, Any] = {}
    for path in set().union(*(leaves for leaves, _ in walked)):
        values = {_text(leaves[path]) if path in leaves else None for leaves, _ in walked}
        fixed[path] = values.pop() if len(values) == 1 else _VARIES
    return required, known, fixed


def build_condition(
    task_id: str, values: Mapping[str, Any], *, config: SimConfig | None = None
) -> dict[str, Any]:
    """Turn the agent's values into a full scenario for check_condition and sim.run.

    Every settable field must be given (no defaults: a default would be an official
    value). Fields all officials share are copied in; derived fields are filled by
    the task's derive hook; the id is the neutral one.
    """
    if not isinstance(values, Mapping):
        raise ConditionRejected("A condition must be an object of field paths to values.")
    try:
        plain = json.loads(json.dumps(dict(values), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ConditionRejected("A condition must be plain JSON values.") from exc

    ranges = RANGES.get(task_id)
    if ranges is None:
        raise GuardSetupError(f"{task_id}: no ranges registered in sim/ranges.py")
    settable = ranges.settable()
    unknown = sorted(set(plain) - set(settable))
    if unknown:
        raise ConditionRejected(
            "Cannot set: " + ", ".join(unknown) + ". Settable: " + ", ".join(settable)
        )
    missing = [p for p in settable if p not in plain]
    if missing:
        raise ConditionRejected("Missing values for: " + ", ".join(missing))

    plcworld_dir = (config or SimConfig.from_env()).plcworld_dir
    required, _known, fixed = _shape(plcworld_dir, task_id)
    scenario: dict[str, Any] = {}

    def put(path: str, value: Any) -> None:
        node = scenario
        *parents, last = path.split("/")
        for part in parents:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise GuardSetupError(f"{task_id}: {path} sits under a non-object field")
            node = child
        node[last] = value

    for path in sorted(required - set(fixed)):  # containers, including empty ones
        put(path, {})
    for path, text in sorted(fixed.items()):
        if path != "id" and text is not _VARIES:
            put(path, json.loads(text))
    for path in settable:
        put(path, plain[path])
    if ranges.derive is not None:
        ranges.derive(scenario)
    return with_neutral_id(scenario)


def check_condition(
    task_id: str, scenario: Mapping[str, Any], *, config: SimConfig | None = None
) -> None:
    """Raise unless the agent may simulate `scenario` on `task_id`.

    Fails closed: a task with no RANGES entry, or a field that varies between
    official conditions but has no rule, is a GuardSetupError.
    """
    if not isinstance(scenario, Mapping):
        raise ConditionRejected("A condition must be an object of values, not an index or a name.")
    try:
        plain = json.loads(json.dumps(dict(scenario), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ConditionRejected("A condition must be plain JSON values.") from exc
    if plain.get("id") != NEUTRAL_ID:
        raise GuardSetupError("simulate must call with_neutral_id() before check_condition()")

    ranges = RANGES.get(task_id)
    if ranges is None:
        raise GuardSetupError(f"{task_id}: no ranges registered in sim/ranges.py")

    plcworld_dir = (config or SimConfig.from_env()).plcworld_dir
    required, known, fixed = _shape(plcworld_dir, task_id)
    leaves, containers = _walk(plain)

    missing = sorted(required - (set(leaves) | containers))
    if missing:
        raise ConditionRejected("Missing fields: " + ", ".join(missing))

    for path in sorted(containers):
        if path not in known or path in fixed:
            raise ConditionRejected(f"{path}: not an object field of this task's conditions")

    for path, value in sorted(leaves.items()):
        if path == "id":
            continue
        rule = ranges.rules.get(path)
        if rule is not None:
            problem = rule(value)
            if problem:
                raise ConditionRejected(f"{path} {problem}")
            continue
        if path not in fixed:
            raise ConditionRejected(f"{path}: not a field of this task's conditions")
        if fixed[path] is _VARIES:
            raise GuardSetupError(
                f"{task_id}: {path} varies between official conditions but has no rule"
            )
        if _text(value) != fixed[path]:
            # Never say what the fixed value is.
            raise ConditionRejected(f"{path} is fixed for this task and cannot be changed")

    if ranges.consistency is not None:
        problem = ranges.consistency(plain)
        if problem:
            raise ConditionRejected(problem)


# Only reasons every task's public prompt already states as a requirement. Any
# other reason is a task-specific oracle rule name and is never passed on.
_PUBLIC_PROBLEMS: dict[str, str] = {
    "no_completion": "not_completed_in_time",
    "completion_deadline_missed": "not_completed_in_time",
    "false_completion": "completion_claimed_wrongly",
    "premature_completion": "completion_claimed_wrongly",
    "result_not_held": "result_not_held",
    "completion_not_held": "result_not_held",
    "operation_without_request": "acted_before_request",
    "motion_before_request": "acted_before_request",
}


def _public_name(rule: str | None) -> str | None:
    """Public problem name for an evaluator rule id, or None.

    Motion checkers name their rules with a "no_" prefix ("no_premature_completion"),
    so an id that is not in the map is looked up again without it. The exact id is
    tried first, so "no_completion" keeps its own meaning.
    """
    if rule is None:
        return None
    return _PUBLIC_PROBLEMS.get(rule) or _PUBLIC_PROBLEMS.get(rule.removeprefix("no_"))


_MAX_PROGRAM_ERROR_CHARS = 600
_MAX_EVENTS = 20  # timeline lines shown; the rest become one "... N more" line


def _events(
    result: RunResult, problems: set[str], config: SimConfig | None
) -> dict[str, Any] | None:
    """The I/O event summary of the agent's own run, or None if the run has none.

    Built from result.io_summary (what each public address did, made by the runner)
    and result.problem_scans. Every name shown is an address from the task's public
    I/O table or a public problem name; every number is a scan count or an I/O value.
    """
    summary = result.io_summary
    if summary is None:
        return None
    signals = load_public_io(result.task_id, (config or SimConfig.from_env()).plcworld_dir)
    flag = completion_flag(signals)

    # (scan, text) for each output's first on and first off, in public I/O order. Later
    # switching shows only in output_changes and last_change_scan.
    timeline: list[tuple[int, str]] = []
    changes: dict[str, int] = {}
    last_change: dict[str, int] = {}
    for signal in signals:
        s = summary.signals.get(signal.address)
        if s is None or signal.direction != "output":
            continue
        if signal.type == "BOOL":
            on, off = "first on", "first off"
        else:
            on, off = "first non-zero", "first back to 0"
        note = " (completion flag)" if signal.address == flag else ""
        if s.first_on is not None:
            timeline.append((s.first_on, f"{signal.address} {on}{note}"))
        if s.first_off is not None:
            timeline.append((s.first_off, f"{signal.address} {off}{note}"))
        if s.changes:
            changes[signal.address] = s.changes
        if s.last_change is not None:
            last_change[signal.address] = s.last_change

    # A scan for a problem only where the evaluator gave one, and only under the public
    # name already in "problems" (two evaluator kinds can share one public name).
    problem_scans: dict[str, int] = {}
    for kind, scan in result.problem_scans.items():
        name = _public_name(kind)
        if name in problems:
            problem_scans[name] = min(scan, problem_scans.get(name, scan))
    timeline += [(scan, f"problem: {name}") for name, scan in sorted(problem_scans.items())]

    timeline.sort(key=lambda event: event[0])  # stable: ties keep the order above
    lines = [f"scan {scan}: {text}" for scan, text in timeline[:_MAX_EVENTS]]
    if len(timeline) > _MAX_EVENTS:
        lines.append(f"... {len(timeline) - _MAX_EVENTS} more")

    flag_summary = summary.signals.get(flag) if flag else None
    return {
        "scans_run": summary.scans,
        "completion_flag": None
        if flag is None
        else {"address": flag, "first_on_scan": flag_summary.first_on if flag_summary else None},
        "timeline": lines,
        "output_changes": changes,
        "last_change_scan": last_change,
        # Public addresses the simulator does not record for this task: no events for
        # them does not mean they stayed off.
        "unobserved": [s.address for s in signals if s.address in summary.unobserved],
        "final_values": {
            s.address: summary.signals[s.address].final
            for s in signals
            if s.address in summary.signals
        },
    }


def filter_for_agent(result: RunResult, *, config: SimConfig | None = None) -> dict[str, Any]:
    """Return the only things the agent may see from a run of its own condition."""
    if result.condition_kind != "custom":
        raise GuardError("refusing to show the agent a result for an official condition")

    if result.status != "ok":
        return {
            "status": "could_not_run",
            "message": "The simulator could not run this condition. Try again.",
        }

    passed = result.task_success is True and result.safety_violation is not True
    out: dict[str, Any] = {
        "status": "ran",
        "task_success": result.task_success,
        "safety_violation": result.safety_violation,
        "outcome": "passed" if passed else "failed",
        "problems": [],
    }

    # The one thing copied from raw: an error in the agent's own program
    # (parse error, profile violation, endless-loop watchdog).
    error = (result.raw or {}).get("error")
    if isinstance(error, Mapping) and error.get("kind") == "model":
        text = f"{error.get('phase')}: {error.get('message')}"
        out["outcome"] = "program_error"
        out["program_error"] = text[:_MAX_PROGRAM_ERROR_CHARS]
        return out

    problems: set[str] = set()
    if not passed:
        for reason in [result.failure_reason, *result.failed_rules]:
            name = _public_name(reason)
            if name is not None:
                problems.add(name)
        if result.safety_violation:
            problems.add("safety_requirement_violated")
        if not problems:
            problems.add("task_requirement_not_met")
    out["problems"] = sorted(problems)
    out["events"] = _events(result, problems, config)  # None: no summary for this task
    return out
