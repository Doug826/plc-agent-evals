"""Tests for the cache key, the hidden-condition guard and the per-task ranges.

The first part needs no PLCWorld. The integration part runs only when
PLCWORLD_DIR points at a PLCWorld clone (it reads official scenarios at test time
and never copies them into this repo).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
from test_public_io import _add_spec, _set_prompt

from sim import SimConfig, guard, run
from sim.cache import cache_key
from sim.models import IOSummary, RunResult, SignalSummary
from sim.range_rules import FIXED, start_pulse
from sim.ranges import RANGES, UNRESOLVED, checked_by_consistency, number

V = "test-commit"


# ---------- cache_key ----------


def test_cache_key_is_deterministic_and_ignores_dict_order() -> None:
    a = cache_key("prog", "MAT-E01", {"x": 1, "y": [1, 2]}, plcworld_version=V)
    b = cache_key("prog", "MAT-E01", {"y": [1, 2], "x": 1}, plcworld_version=V)
    assert a == b
    assert len(a) == 64


@pytest.mark.parametrize(
    "change",
    [
        lambda: cache_key("prog ", "MAT-E01", 0, plcworld_version=V),  # program as given
        lambda: cache_key("prog", "MAT-E02", 0, plcworld_version=V),
        lambda: cache_key("prog", "MAT-E01", 1, plcworld_version=V),
        lambda: cache_key("prog", "MAT-E01", 0, plcworld_version="other"),
    ],
)
def test_cache_key_changes_with_each_input(change: Any) -> None:
    assert change() != cache_key("prog", "MAT-E01", 0, plcworld_version=V)


def test_official_index_and_custom_scenario_never_share_a_key() -> None:
    assert cache_key("p", "T", 0, plcworld_version=V) != cache_key(
        "p", "T", {"index": 0}, plcworld_version=V
    )


@pytest.mark.parametrize("bad", [True, -1, {"x": math.nan}, "0"])
def test_cache_key_rejects_bad_conditions(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        cache_key("p", "T", bad, plcworld_version=V)


# ---------- ranges ----------


def test_number_rule() -> None:
    r = number(0.1, 0.2)
    assert r(0.1) is None and r(0.2) is None and r(0.15) is None
    assert r(0.21) and r(True) and r("0.15") and r(math.nan)
    ri = number(1, 100, integer=True)
    assert ri(1) is None and ri(50.0) and ri(101)


def test_settable_leaves_out_derived_fields() -> None:
    mat = RANGES["MAT-E01"]
    assert "stimulus" in mat.rules and mat.rules["stimulus"] is checked_by_consistency
    # The Start scan is kept fixed (no stated range): derived, never settable.
    assert mat.rules["parameters/start_scan"] is checked_by_consistency
    assert mat.settable() == ["parameters/parent_parameters/grip_seconds"]
    for task_id in ("MAT-E02", "MAT-E03", "MAT-E08"):
        assert "parameters/start_scan" not in RANGES[task_id].settable(), task_id


def test_start_scan_kept_fixed_with_its_pulse() -> None:
    e01 = RANGES["MAT-E01"]
    assert e01.derive is not None and e01.consistency is not None
    scenario: dict[str, Any] = {"parameters": {}}
    e01.derive(scenario)
    assert e01.consistency(scenario) is None
    moved = {**scenario, "parameters": {"start_scan": 30}}
    assert e01.consistency(moved) == "parameters/start_scan " + FIXED
    late_pulse = {**scenario, "stimulus": [scenario["stimulus"][0], *start_pulse(30)]}
    assert e01.consistency(late_pulse) == "stimulus " + FIXED
    e03 = RANGES["MAT-E03"]
    assert e03.derive is not None and e03.consistency is not None
    custom: dict[str, Any] = {"parameters": {}, "stimulus": [{"scan": 0, "set": {"D10": 6}}]}
    e03.derive(custom)
    assert e03.rules["stimulus"](custom["stimulus"]) is None
    assert e03.consistency(custom) is None
    assert e03.rules["stimulus"]([{"scan": 0, "set": {"D10": 6}}, *start_pulse(30)])


def test_fixed_at_default_fields_are_not_settable() -> None:
    kept = {
        "MAT-E08": [
            "parameters/parent_parameters/partial_entry",
            "parameters/parent_parameters/return_one",
        ],
        "MAT-H02": ["parameters/box_arrivals"],
        "MAT-H05": ["parameters/insert_arrivals"],
        "MAT-H06": ["parameters/splice_axis_speed"],
        "MAT-H07": ["parameters/core_arrivals"],
    }
    for task_id, paths in kept.items():
        assert RANGES[task_id].kept_fixed() == paths, task_id
        for path in paths:
            assert path not in RANGES[task_id].settable()
            assert RANGES[task_id].rules[path]([0, 1]) == FIXED
    # MAT-E08: the default (off) may be written out, anything else may not.
    rule = RANGES["MAT-E08"].rules["parameters/parent_parameters/return_one"]
    assert rule(False) is None and rule(True) == FIXED and rule(0) == FIXED


def test_mat_h05_rejects_are_the_two_public_choices() -> None:
    rule = RANGES["MAT-H05"].rules["parameters/rejects"]
    assert "parameters/rejects" in RANGES["MAT-H05"].settable()
    assert rule([2, 5]) is None and rule([1, 4]) is None and rule([2.0, 5.0]) is None
    for bad in ([5, 2], [4, 1], [1, 5], [2, 4], [2], [2, 5, 1], [3, 6], "2,5", None):
        assert rule(bad), bad


def test_mat_h05_seat_gap_is_8_or_12_mm() -> None:
    rule = RANGES["MAT-H05"].rules["parameters/seat_gap"]
    assert rule(0.008) is None and rule(0.012) is None
    for bad in (0.0079, 0.0081, 0.01, 0.0119, 0.0121, 8, 12, 0, True):
        assert rule(bad), bad


def _jobs(task_id: str, *jobs: dict[str, Any]) -> list[dict[str, Any]]:
    """Agent-written requests, numbered and completed by the task's derive hook."""
    derive = RANGES[task_id].derive
    assert derive is not None
    scenario: dict[str, Any] = {"jobs": [dict(j) for j in jobs]}
    derive(scenario)
    return scenario["jobs"]


# Per-request bounds from each prompt's "Request and response ranges" table:
# {task: {field: (min, max)}}. Written out again here so that widening (or narrowing)
# any bound in sim/ranges_motion.py fails a test.
_JOB_BOUNDS: dict[str, dict[str, tuple[int, int]]] = {
    "MOT-H01": {
        "lane": (0, 1),
        "target": (90, 90),
        "aux": (690, 710),
        "arrival_ms": (50, 8000),
        "deadline_ms": (90000, 90000),
    },
    **{
        task_id: {
            "lane": (0, 1),
            "target": (90, 180),
            "aux": (700, 700),
            "arrival_ms": (40, 10000),
            "deadline_ms": deadline,
            "cancel_after_ms": (0, 0),
        }
        for task_id, deadline in (
            ("MOT-H02", (180000, 180000)),
            ("MOT-H04", (180000, 180000)),
            ("MOT-H07", (180000, 220000)),
            ("MOT-H09", (180000, 270000)),
            ("MOT-H11", (65000, 180000)),
        )
    },
}


def _low_job(task_id: str) -> dict[str, Any]:
    return {name: lo for name, (lo, _) in _JOB_BOUNDS[task_id].items()}


@pytest.mark.parametrize("task_id", sorted(_JOB_BOUNDS))
def test_jobs_rule_bounds_each_request(task_id: str) -> None:
    rule = RANGES[task_id].rules["jobs"]
    low = _low_job(task_id)
    high = {name: hi for name, (_, hi) in _JOB_BOUNDS[task_id].items()}
    built = _jobs(task_id, low, high)
    assert rule(built) is None
    assert [j["id"] for j in built] == [1, 2]
    if task_id == "MOT-H01":
        assert set(built[0]) == {"id", *low}  # no cancel field, no record
    else:
        assert all(j["record"] is None for j in built)
    for name, (lo, hi) in _JOB_BOUNDS[task_id].items():
        for value in (lo, hi):
            if name == "lane":  # two requests must use both lanes, so check one alone
                assert rule(_jobs(task_id, {**low, name: value})) is None, (name, value)
                continue
            assert rule(_jobs(task_id, {**low, name: value}, high)) is None, (name, value)
        for value in (lo - 1, hi + 1, lo + 0.5 if lo < hi else lo - 0.5, str(lo), None, True):
            problem = rule(_jobs(task_id, {**low, name: value}, high))
            assert problem and problem.startswith(f"each request's {name} "), (name, value)
    # Shape: exactly the ranged fields; record fixed; ids distinct.
    assert rule(_jobs(task_id, {**low, "extra": 1}, high))
    assert rule(_jobs(task_id, {k: v for k, v in low.items() if k != "aux"}, high))
    if task_id != "MOT-H01":
        assert rule([{**built[0], "record": 3}, built[1]])
    assert rule([built[0], {**built[1], "id": 1}])
    if task_id == "MOT-H01":
        assert rule(_jobs(task_id, {**low, "cancel_after_ms": 0}, high))


_DISCRETE_REQUESTS = {
    "MOT-M07": {"request/first": (240, 255), "request/second": (560, 580),
                "request/depth": (30, 35), "request/reach": (70, 80)},
    "MOT-M11": {"request/first": (90, 105), "request/second": (160, 180),
                "request/depth1": (35, 45), "request/depth2": (60, 70)},
    "MOT-M13": {"request/angle": (20, 25), "request/target": (290, 300),
                "request/receive": (40, 50)},
    "MOT-M16": {"request/target": (200, 210), "request/depth": (70, 80)},
    "MOT-M19": {"request/first": (180, 195), "request/second": (400, 420),
                "request/lane": (40, 100)},
}  # fmt: skip


@pytest.mark.parametrize("task_id", sorted(_DISCRETE_REQUESTS))
def test_motion_request_domains_are_the_listed_values(task_id: str) -> None:
    for path, (a, b) in _DISCRETE_REQUESTS[task_id].items():
        rule = RANGES[task_id].rules[path]
        assert rule(a) is None and rule(b) is None, path
        for bad in (a - 1, a + 1, (a + b) / 2, b - 1, b + 1):
            assert rule(bad), (path, bad)


@pytest.mark.parametrize("task_id", sorted(_JOB_BOUNDS))
def test_jobs_count_is_one_to_four_with_both_lanes(task_id: str) -> None:
    """Authors' convention of 21 Dec: 1 to 4 requests; with more than one, both lanes."""
    rule = RANGES[task_id].rules["jobs"]
    low = _low_job(task_id)
    other = {**low, "lane": 1 - low["lane"]}
    assert rule(_jobs(task_id, low)) is None
    assert rule(_jobs(task_id, other)) is None  # one request may use either lane
    for count in range(2, 5):
        mixed = [low if i % 2 == 0 else other for i in range(count)]
        assert rule(_jobs(task_id, *mixed)) is None, count
        problem = rule(_jobs(task_id, *[low] * count))
        assert problem and "both lanes" in problem, count
    assert rule(_jobs(task_id))
    assert rule(_jobs(task_id, *[low, other] * 2, low))  # 5 requests


def test_jobs_derive_puts_each_lane_in_arrival_order() -> None:
    low = _low_job("MOT-H11")
    late, early = {**low, "arrival_ms": 9000}, {**low, "arrival_ms": 100}
    other = {**low, "lane": 1, "arrival_ms": 5000}
    built = _jobs("MOT-H11", late, other, early)
    assert [(j["lane"], j["arrival_ms"]) for j in built] == [(0, 100), (1, 5000), (0, 9000)]
    assert [j["id"] for j in built] == [1, 2, 3]
    assert RANGES["MOT-H11"].rules["jobs"](built) is None
    # No order check and no joint check beyond the per-field bounds.
    assert RANGES["MOT-H11"].consistency is None
    for task_id in _JOB_BOUNDS:
        assert RANGES[task_id].consistency is None


@pytest.mark.parametrize(
    ("s", "v", "limit", "ok"),
    [
        (-450, 800, -230, True),  # official "normal"
        (450, -650, 250, True),  # official "reverse"
        (-450, -650, 250, False),  # moving away from the limit
        (-240, 800, -230, False),  # cannot stop in 10 mm at 800 mm/s
        (0, 0, 100, False),  # not moving
    ],
)
def test_mot_e03_combinations(s: int, v: int, limit: int, ok: bool) -> None:
    consistency = RANGES["MOT-E03"].consistency
    assert consistency is not None
    problem = consistency({"initial": {"s": s, "s_velocity": v, "limit": limit}})
    assert (problem is None) == ok


# ---------- filter_for_agent ----------


def _result(**kw: Any) -> RunResult:
    base: dict[str, Any] = {
        "task_id": "MAT-E01",
        "condition_kind": "custom",
        "scenario_sha256": "abc",
        "status": "ok",
        "duration_s": 1.0,
        "attempts": 1,
        "program_sha256": "def",
        "trace_sha256": "123",
        "raw": {"scenario_index": 3, "elapsed_seconds": 0.5, "oracle_rules": ["secret"]},
    }
    base.update(kw)
    return RunResult(**base)


def test_filter_refuses_official_results() -> None:
    with pytest.raises(guard.GuardError):
        guard.filter_for_agent(_result(condition_kind="official", official_index=0))


def test_filter_passed_shows_nothing_identifying() -> None:
    out = guard.filter_for_agent(_result(task_success=True, safety_violation=False))
    assert out == {
        "status": "ran",
        "task_success": True,
        "safety_violation": False,
        "outcome": "passed",
        "problems": [],
        "events": None,  # this result has no I/O summary
    }
    text = json.dumps(out)
    for leak in ("scenario_index", "elapsed", "trace", "123", "secret", "oracle"):
        assert leak not in text


def test_filter_maps_rules_to_public_problems_only() -> None:
    out = guard.filter_for_agent(
        _result(
            task_success=False,
            safety_violation=True,
            failure_reason="false_completion",
            failed_rules=["false_completion", "some_task_specific_rule"],
        )
    )
    assert out["outcome"] == "failed"
    assert out["problems"] == ["completion_claimed_wrongly", "safety_requirement_violated"]


def test_motion_rule_ids_with_no_prefix_map_to_public_names() -> None:
    """Motion checkers prefix rule ids with "no_"; the exact id still wins."""
    out = guard.filter_for_agent(
        _result(
            task_success=False,
            safety_violation=False,
            failed_rules=["no_premature_completion", "no_result_not_held", "no_excess_sway"],
        )
    )
    assert out["problems"] == ["completion_claimed_wrongly", "result_not_held"]
    out = guard.filter_for_agent(_result(task_success=False, failure_reason="no_completion"))
    assert out["problems"] == ["not_completed_in_time"]


def test_filter_unknown_failure_is_generic() -> None:
    out = guard.filter_for_agent(
        _result(task_success=False, safety_violation=False, failed_rules=["buffer_limit_x"])
    )
    assert out["problems"] == ["task_requirement_not_met"]


def test_filter_program_error_and_infra() -> None:
    out = guard.filter_for_agent(
        _result(
            task_success=False,
            raw={"error": {"kind": "model", "phase": "program_scan", "message": "Watchdog"}},
        )
    )
    assert out["outcome"] == "program_error" and "Watchdog" in out["program_error"]
    infra = guard.filter_for_agent(_result(status="infra_error", infra_reason="bridge_timeout"))
    assert infra["status"] == "could_not_run" and "bridge" not in json.dumps(infra)


def test_cache_schema_is_2_and_part_of_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    import sim.cache

    assert sim.cache.CACHE_SCHEMA == 2
    key = cache_key("prog", "MAT-E01", {"x": 1}, plcworld_version=V)
    monkeypatch.setattr(sim.cache, "CACHE_SCHEMA", 1)
    assert cache_key("prog", "MAT-E01", {"x": 1}, plcworld_version=V) != key


# ---------- filter_for_agent: the I/O event summary ----------

EVENT_IO = [
    {"address": "X10", "direction": "input", "type": "BOOL", "meaning": "Start."},
    {"address": "D10", "direction": "input", "type": "INT", "meaning": "Count."},
    {"address": "Y2", "direction": "output", "type": "BOOL", "meaning": "Completion claim."},
    {"address": "Y20", "direction": "output", "type": "BOOL", "meaning": "grip."},
    {"address": "D20", "direction": "output", "type": "DINT", "meaning": "Speed command."},
]
HIDDEN_ADDRESS = "M_PLANT_SECRET_7"
HIDDEN_KIND = "oracle_secret_kind"


def _public_world(root: Path, io: list[dict[str, str]]) -> SimConfig:
    rows = "".join(f"| {r['address']} | {r['type']} | {r['direction']} | x |\n" for r in io)
    _set_prompt(
        root, "# MAT-E01\n\n| Address | Type | Direction | Meaning |\n|---|---|---|---|\n" + rows
    )
    _add_spec(root, io)
    return SimConfig(plcworld_dir=root)


def _sig(
    first_on: int | None, first_off: int | None, changes: int, final: int, last: int | None = None
) -> SignalSummary:
    last = (
        last
        if last is not None
        else max((x for x in (first_on, first_off) if x is not None), default=None)
    )
    return SignalSummary(
        first_on=first_on, first_off=first_off, changes=changes, last_change=last, final=final
    )


def _summary(*, unobserved: list[str] | None = None, **signals: SignalSummary) -> IOSummary:
    return IOSummary(scans=1600, signals=signals, unobserved=unobserved or [])


def test_events_for_a_passing_run(fake_plcworld: Path) -> None:
    config = _public_world(fake_plcworld, EVENT_IO)
    summary = _summary(
        X10=_sig(5, 6, 2, 0),
        D10=_sig(0, None, 1, 1),
        Y2=_sig(25, None, 1, 1),
        Y20=_sig(5, None, 1, 1),
        D20=_sig(6, 20, 3, 4, last=900),
        unobserved=["D10", "NOT_PUBLIC"],
    )
    result = _result(task_success=True, safety_violation=False, io_summary=summary)
    out = guard.filter_for_agent(result, config=config)
    assert out["outcome"] == "passed" and out["problems"] == []
    assert out["events"] == {
        "scans_run": 1600,
        "completion_flag": {"address": "Y2", "first_on_scan": 25},
        # Outputs only, in scan order; inputs appear only in final_values.
        "timeline": [
            "scan 5: Y20 first on",
            "scan 6: D20 first non-zero",
            "scan 20: D20 first back to 0",
            "scan 25: Y2 first on (completion flag)",
        ],
        "output_changes": {"Y2": 1, "Y20": 1, "D20": 3},
        "last_change_scan": {"Y2": 25, "Y20": 5, "D20": 900},  # D20 kept moving after 20
        "unobserved": ["D10"],  # only public addresses are ever named
        "final_values": {"X10": 0, "D10": 1, "Y2": 1, "Y20": 1, "D20": 4},
    }


def test_events_show_scans_for_public_problems_only(fake_plcworld: Path) -> None:
    config = _public_world(fake_plcworld, EVENT_IO)
    result = _result(
        task_success=False,
        safety_violation=False,
        failure_reason="false_completion",
        failed_rules=["false_completion"],
        problem_scans={"false_completion": 3, "premature_completion": 1, HIDDEN_KIND: 0},
        io_summary=_summary(Y2=_sig(1, None, 1, 1)),
    )
    out = guard.filter_for_agent(result, config=config)
    assert out["problems"] == ["completion_claimed_wrongly"]
    assert out["events"]["timeline"] == [
        "scan 1: Y2 first on (completion flag)",
        "scan 1: problem: completion_claimed_wrongly",  # earliest of the two kinds
    ]
    assert HIDDEN_KIND not in json.dumps(out)


def test_problem_scan_without_the_problem_in_the_list_is_not_shown(fake_plcworld: Path) -> None:
    config = _public_world(fake_plcworld, EVENT_IO)
    result = _result(
        task_success=False,
        safety_violation=False,
        failed_rules=["buffer_limit_x"],
        problem_scans={"result_not_held": 9},  # a checker scan the verdict did not use
        io_summary=_summary(),
    )
    out = guard.filter_for_agent(result, config=config)
    assert out["problems"] == ["task_requirement_not_met"]
    assert out["events"]["timeline"] == []


def test_timeline_is_capped_at_twenty(fake_plcworld: Path) -> None:
    io = [
        {"address": f"Y{20 + i}", "direction": "output", "type": "BOOL", "meaning": "x"}
        for i in range(15)
    ]
    config = _public_world(fake_plcworld, io)
    signals = {f"Y{20 + i}": _sig(100 - i, 200 + i, 2, 0) for i in range(15)}
    summary = IOSummary(scans=1600, signals=signals)
    out = guard.filter_for_agent(_result(task_success=True, io_summary=summary), config=config)
    timeline = out["events"]["timeline"]
    assert len(timeline) == 21 and timeline[-1] == "... 10 more"
    assert timeline[0] == "scan 86: Y34 first on" and timeline[19] == "scan 204: Y24 first off"
    assert out["events"]["completion_flag"] is None  # no Y2 and no "complete" output


def test_events_never_show_addresses_outside_the_public_table(fake_plcworld: Path) -> None:
    config = _public_world(fake_plcworld, EVENT_IO)
    summary = IOSummary(
        scans=1600,
        signals={"Y2": _sig(4, None, 1, 1), HIDDEN_ADDRESS: _sig(1, 2, 2, 0)},
        unobserved=[HIDDEN_ADDRESS + "_2"],
    )
    out = guard.filter_for_agent(
        _result(task_success=False, safety_violation=False, io_summary=summary), config=config
    )
    text = json.dumps(out)
    for leak in (HIDDEN_ADDRESS, "scenario_index", "elapsed", "123", "secret", "oracle", "raw"):
        assert leak not in text, leak
    assert set(out["events"]["final_values"]) == {"Y2"}


def test_program_error_has_no_events(fake_plcworld: Path) -> None:
    config = _public_world(fake_plcworld, EVENT_IO)
    result = _result(
        task_success=False,
        io_summary=_summary(Y2=_sig(1, None, 1, 1)),
        raw={"error": {"kind": "model", "phase": "program_scan", "message": "range"}},
    )
    out = guard.filter_for_agent(result, config=config)
    assert out["outcome"] == "program_error" and "events" not in out


def test_check_condition_requires_the_neutral_id() -> None:
    with pytest.raises(guard.GuardSetupError):
        guard.check_condition("MAT-E01", {"id": "E01_0"})


# ---------- integration with a PLCWorld clone ----------

_DIR = os.environ.get("PLCWORLD_DIR")
PLCWORLD = Path(_DIR).resolve() if _DIR else None
needs_plcworld = pytest.mark.skipif(
    PLCWORLD is None or not (PLCWORLD / "evaluator" / "evaluate.py").is_file(),
    reason="PLCWORLD_DIR is not set or does not hold a PLCWorld clone",
)


def _config() -> SimConfig:
    assert PLCWORLD is not None
    return SimConfig.from_env()


def _get(scenario: dict[str, Any], path: str) -> Any:
    node: Any = scenario
    for part in path.split("/"):
        node = node[part]
    return node


@pytest.mark.integration
@needs_plcworld
def test_every_task_loads_its_official_scenarios() -> None:
    assert PLCWORLD is not None
    rows = json.loads((PLCWORLD / "evaluator" / "manifest.json").read_text())["tasks"]
    for row in rows:
        assert len(guard._official_scenarios(PLCWORLD, row["id"])) == row["conditions"]


def _has(scenario: dict[str, Any], path: str) -> bool:
    try:
        _get(scenario, path)
    except (KeyError, TypeError):
        return False
    return True


# Official conditions whose value of a field kept fixed (no stated range) differs from
# the fixed value: they cannot be rebuilt and are rejected as they stand, and the
# rejection must name that field. {task: paths}
_KEPT_FIXED_DIFFERS = {
    "MAT-E01": ("parameters/start_scan", "stimulus"),
    "MAT-E02": ("parameters/start_scan", "stimulus"),
    "MAT-E03": ("parameters/start_scan", "stimulus"),
    "MAT-E08": ("parameters/start_scan", "stimulus"),
    "MAT-H02": ("parameters/box_arrivals",),
    "MAT-H05": ("parameters/insert_arrivals",),
    "MAT-H06": ("parameters/splice_axis_speed",),
    "MAT-H07": ("parameters/core_arrivals",),
    "MAT-H01": (
        "parameters/cut_depths/1",
        "parameters/cut_depths/2",
        "parameters/cut_depths/3",
        "parameters/cut_depths/4",
        "parameters/probe_speed",
    ),
}

# Fields kept at a value no official condition uses (study conventions of 21 Dec):
# every official is rejected as it stands, and must be accepted, and rebuild, once
# the convention value is put in.
_MOTION_KEPT = {"start_ms": 30, "past_module_count": 1}


def _m15_start_at_5(official: dict[str, Any]) -> dict[str, Any]:
    stimulus = official["stimulus"]
    return {**official, "stimulus": [stimulus[0], *start_pulse(5)]}


_SET_TO_CONVENTION: dict[str, Any] = {
    "MAT-M15": _m15_start_at_5,
    **{
        task: (lambda official: {**official, **_MOTION_KEPT})
        for task in ("MOT-M07", "MOT-M11", "MOT-M13", "MOT-M16", "MOT-M19")
    },
}


def _without_ids(scenario: dict[str, Any]) -> dict[str, Any]:
    """Request ids are numbered by derive (kept fixed), so compare without them."""
    if not isinstance(scenario.get("jobs"), list):
        return scenario
    jobs = [{k: v for k, v in j.items() if k != "id"} for j in scenario["jobs"]]
    return {**scenario, "jobs": jobs}


@pytest.mark.integration
@needs_plcworld
@pytest.mark.parametrize("task_id", sorted(set(RANGES) - set(UNRESOLVED)))
def test_rebuilding_each_official_from_its_values_gives_it_back(task_id: str) -> None:
    """build_condition must reproduce an official condition exactly (id aside) from
    just its settable values, or the fixed fields or the derive hook are wrong.

    An official that leaves out an optional settable field (the task default applies)
    cannot be rebuilt from values, so it is checked as it stands instead: the rules
    must still accept it. A failure here can mean an official value lies outside the
    range read from the prompt; do not widen the range to fit, flag it for review.
    UNRESOLVED tasks are left out here (`make ci` allows no skips); they are covered
    by test_unresolved_tasks_reject_every_condition.

    Kept-fixed fields: request ids are compared after removing them (derive numbers
    them; the official ids are still accepted as they stand). A FixedAtDefault field
    written out at its default is dropped before comparing. An official whose kept-
    fixed value differs from the fixed one (_KEPT_FIXED_DIFFERS) must be rejected for
    that field, and every task must still have an official that is accepted.
    """
    assert PLCWORLD is not None
    config = _config()
    ranges = RANGES[task_id]
    settable = ranges.settable()
    accepted = 0
    for official in guard._official_scenarios(PLCWORLD, task_id):
        as_neutral = {**official, "id": guard.NEUTRAL_ID}
        if task_id in _SET_TO_CONVENTION:
            with pytest.raises(guard.ConditionRejected):
                guard.check_condition(task_id, as_neutral, config=config)
            official = _SET_TO_CONVENTION[task_id](official)
            as_neutral = {**official, "id": guard.NEUTRAL_ID}
        if task_id in _KEPT_FIXED_DIFFERS and _differs_from_fixed(task_id, official):
            with pytest.raises(guard.ConditionRejected) as rejected:
                guard.check_condition(task_id, as_neutral, config=config)
            assert str(rejected.value).startswith(_KEPT_FIXED_DIFFERS[task_id]), rejected.value
            assert FIXED in str(rejected.value) or "Start pulse" in str(rejected.value)
            continue
        guard.check_condition(task_id, as_neutral, config=config)
        accepted += 1
        if not all(_has(official, p) for p in settable):
            continue
        values = {p: _get(official, p) for p in settable}
        if "jobs" in values:
            values["jobs"] = _without_ids(official)["jobs"]
        built = guard.build_condition(task_id, values, config=config)
        expected = json.loads(json.dumps(as_neutral))
        for path in ranges.kept_fixed():
            if _has(expected, path):
                *parents, last = path.split("/")
                del _get(expected, "/".join(parents))[last]
        assert _without_ids(built) == _without_ids(expected)
        guard.check_condition(task_id, built, config=config)
    assert accepted > 0


def _differs_from_fixed(task_id: str, official: dict[str, Any]) -> str | None:
    """The first kept-fixed field of the official that differs from what build_condition
    fills (a Start scan other than the default 3, or a FixedAtDefault field it
    rejects), or None."""
    paths = _KEPT_FIXED_DIFFERS[task_id]
    if paths[0] == "parameters/start_scan":
        if _has(official, paths[0]) and _get(official, paths[0]) != 3:
            return paths[0]
        return None
    for path in paths:
        if _has(official, path) and RANGES[task_id].rules[path](_get(official, path)):
            return path
    return None


def test_unresolved_tasks_have_no_rule_for_their_unresolved_fields() -> None:
    for task_id, paths in UNRESOLVED.items():
        assert task_id in RANGES
        for path in paths:
            assert path not in RANGES[task_id].rules, (task_id, path)


def test_unresolved_tasks_reject_every_condition() -> None:
    for task_id in UNRESOLVED:
        consistency = RANGES[task_id].consistency
        assert consistency is not None and consistency({}), task_id


def test_material_and_motion_combination_checks() -> None:
    from sim.ranges_material import MATERIAL
    from sim.ranges_motion import MOTION

    m15 = MATERIAL["MAT-M15"].consistency
    assert m15 is not None
    assert m15({"parameters": {"return_one": True, "partial_entry": True}})
    assert m15({"parameters": {"return_one": True, "partial_entry": False}}) is None
    h02 = MATERIAL["MAT-H02"].consistency
    assert h02 is not None
    assert h02({"parameters": {"orders_a": [20, 10], "orders_b": [0, 1]}})
    assert h02({"parameters": {"orders_a": [0, 10], "orders_b": [5, 5]}}) is None
    e12 = MOTION["MOT-E12"].consistency
    assert e12 is not None
    assert e12({"initial": {"b": 120, "target": 150}})
    assert e12({"initial": {"b": 150, "target": 150}}) is None


def test_request_stimulus_takes_request_words_and_adds_the_start_pulse() -> None:
    m01 = RANGES["MAT-M01"]
    rule, derive = m01.rules["stimulus"], m01.derive
    assert derive is not None
    scenario: dict[str, Any] = {"stimulus": [{"scan": 0, "set": {"D10": 250}}]}
    derive(scenario)
    assert len(scenario["stimulus"]) == 3 and rule(scenario["stimulus"]) is None
    assert rule([{"scan": 0, "set": {"D10": 500}}]) is not None  # not derived: refused
    moved = [{"scan": 0, "set": {"D10": 250}}, *scenario["stimulus"][1:]]
    moved[1] = {"scan": moved[1]["scan"] + 1, "set": {"X10": 1}}
    assert rule(moved) is not None
    m05 = RANGES["MAT-M05"].rules["stimulus"]
    pulse = scenario["stimulus"][1:]
    ok = {"D10": 4, "D11": 0, "D12": 1, "D13": 1, "D14": 0}
    assert m05([{"scan": 0, "set": ok}, *pulse]) is None
    assert m05([{"scan": 0, "set": {**ok, "D11": 1}}, *pulse]) is not None


@pytest.mark.integration
@needs_plcworld
def test_build_rejects_missing_unknown_and_out_of_range() -> None:
    config = _config()
    grip = "parameters/parent_parameters/grip_seconds"
    with pytest.raises(guard.ConditionRejected, match="Missing"):
        guard.build_condition("MAT-E01", {}, config=config)
    with pytest.raises(guard.ConditionRejected, match="Cannot set"):
        guard.build_condition("MAT-E01", {grip: 0.1, "parameters/buffer_min": 0}, config=config)
    # The Start scan is kept fixed: no longer settable, in any form.
    for start in (3, 30):
        with pytest.raises(guard.ConditionRejected, match="Cannot set: parameters/start_scan"):
            guard.build_condition(
                "MAT-E01", {grip: 0.1, "parameters/start_scan": start}, config=config
            )
    built = guard.build_condition("MAT-E01", {grip: 0.3}, config=config)
    with pytest.raises(guard.ConditionRejected, match="0.1 to 0.2"):
        guard.check_condition("MAT-E01", built, config=config)


@pytest.mark.integration
@needs_plcworld
def test_built_copy_scores_exactly_like_the_official_run() -> None:
    config = _config()
    program = (Path(__file__).parent / "fixtures" / "mat_e01_program.st").read_text()
    built = guard.build_condition(
        "MAT-E01", {"parameters/parent_parameters/grip_seconds": 0.2}, config=config
    )
    guard.check_condition("MAT-E01", built, config=config)
    custom = run("MAT-E01", built, program, config=config)
    official = run("MAT-E01", 1, program, config=config)  # case_02: grip 0.2, start 3
    assert custom.status == official.status == "ok"
    assert custom.task_success == official.task_success
    assert custom.trace_sha256 == official.trace_sha256
    assert guard.filter_for_agent(custom)["outcome"] == "passed"


# ---------- fixes from the independent range reviews ----------


def test_mot_e03_check_includes_coast_and_command_cap() -> None:
    consistency = RANGES["MOT-E03"].consistency
    assert consistency is not None
    # 800 mm/s: 32 mm coasting + 80 mm braking at 4000 mm/s^2 = 112 mm needed.
    assert consistency({"initial": {"s": -340, "s_velocity": 800, "limit": -230}})
    assert consistency({"initial": {"s": -350, "s_velocity": 800, "limit": -230}}) is None


def test_mot_m19_lane_is_one_of_the_two_grooves() -> None:
    lane = RANGES["MOT-M19"].rules["request/lane"]
    assert lane(40) is None and lane(100) is None and lane(70)


def test_mot_e14_hook_must_be_swaying() -> None:
    consistency = RANGES["MOT-E14"].consistency
    assert consistency is not None
    assert consistency({"initial": {"c": 0, "c_velocity": 0}})
    assert consistency({"initial": {"c": 0, "c_velocity": 2.5}}) is None


def test_mat_h09_goals_fit_the_stock() -> None:
    consistency = RANGES["MAT-H09"].consistency
    assert consistency is not None
    assert consistency({"parameters": {"goals": [95] * 6}})
    assert consistency({"parameters": {"goals": [90] * 6}}) is None


# ---------- tasks unlocked on 15 Dec (fields with no stated range kept fixed) ----------

_RESPONSES_H02 = ("a", "b", "c", "d", "s3_0", "s3_1", "s4_0", "s4_1")
_REQ = {"lane": 0, "target": 120, "aux": 700, "arrival_ms": 40, "cancel_after_ms": 0}


def _requests(deadline: int) -> list[dict[str, Any]]:
    return [
        {**_REQ, "deadline_ms": deadline},
        {**_REQ, "lane": 1, "target": 180, "arrival_ms": 2000, "deadline_ms": deadline},
    ]


def _responses(*names: str) -> dict[str, float]:
    return {f"parameters/{n}_response": 0.9 for n in names}


# In-range values for every settable field, written from the ranges in sim/ranges*.py.
_UNLOCKED: dict[str, dict[str, Any]] = {
    "MAT-E02": {"parameters/grip_seconds": 0.15},
    "MAT-E03": {
        "parameters/parent_parameters/grip_seconds": 0.1,
        "stimulus": [{"scan": 0, "set": {"D10": 5}}],
    },
    "MAT-E08": {"parameters/parent_parameters/belt_speed": 0.42},
    "MAT-H02": {
        "parameters/arrival_pitch": 1.5,
        "parameters/box_exit_delay": 4,
        "parameters/cart_speed": 0.4,
        "parameters/close_a": 2,
        "parameters/close_b": 3,
        "parameters/exit_a": 2,
        "parameters/exit_b": 5,
        "parameters/orders_a": [0, 12],
        "parameters/orders_b": [3, 20],
        "parameters/packing_speed": 0.5,
        "parameters/transfer_speed": 0.45,
    },
    "MAT-H05": {
        "parameters/exit_delay": 2,
        "parameters/index_speed": 0.7,
        "parameters/insert_speed": 0.4,
        "parameters/inspect_s": 3,
        "parameters/rejects": [1, 4],
        "parameters/rework_speed": 0.3,
        "parameters/seat_gap": 0.012,
    },
    "MAT-H06": {
        "parameters/batch_arrivals": [0, 3, 6, 9, 12],
        "parameters/exit_delay": 1,
        "parameters/feed_speed": 0.1,
        "parameters/orders/a": [800, 600, 1000],
        "parameters/orders/b": [1100, 900, 700],
        "parameters/pull_speed": 0.12,
        "parameters/spare_arrival": 20,
    },
    "MAT-H07": {
        "parameters/b_arrival": 5,
        "parameters/core_speed": 0.2,
        "parameters/exit_delay": 5,
        "parameters/lengths": [1.0, 0.7, 0.8],
        "parameters/origin_b": 0.15,
        "parameters/tape_speed": 0.3,
        "parameters/wind_speed": 0.08,
    },
    "MOT-H01": {
        **_responses("a", "b", "c", "d", "e", "f"),
        "jobs": [
            {"lane": 0, "target": 90, "aux": 695, "arrival_ms": 50, "deadline_ms": 90000},
            {"lane": 1, "target": 90, "aux": 705, "arrival_ms": 3000, "deadline_ms": 90000},
        ],
    },
    "MOT-H02": {**_responses(*_RESPONSES_H02), "jobs": _requests(180000)},
    "MOT-H04": {**_responses(*_RESPONSES_H02), "jobs": _requests(180000)},
    "MOT-H07": {
        **_responses(*_RESPONSES_H02, "s3_2", "s3_3", "s4_2"),
        "jobs": _requests(200000),
    },
    "MOT-H09": {**_responses(*_RESPONSES_H02, "s3_2"), "jobs": _requests(250000)},
    "MOT-H11": {**_responses(*_RESPONSES_H02, "s4_2"), "jobs": _requests(70000)},
    # Unlocked on 21 Dec with the PLCWorld authors' conventions.
    "MAT-H01": {"parameters/a_release_s": 2, "parameters/exit_ready_s": 30},
    "MAT-M15": {
        "parameters/belt_speed": 0.4,
        "parameters/dispatch_speed": 0.25,
        "parameters/partial_entry": False,
        "parameters/return_one": True,
        "stimulus": [{"scan": 0, "set": {"D10": 3}}],
    },
    "MOT-M07": {
        "mark": 75,
        "module_duration_ms": 350,
        **_responses("a", "b", "c"),
        "request/depth": 35,
        "request/first": 240,
        "request/reach": 80,
        "request/second": 560,
    },
    "MOT-M11": {
        "initial/a": 2,
        "mark": 70,
        "module_duration_ms": 300,
        **_responses("a", "b", "c"),
        "request/depth1": 45,
        "request/depth2": 60,
        "request/first": 105,
        "request/second": 160,
    },
    "MOT-M13": {
        "initial/a": 0,
        "mark": 80,
        "module_duration_ms": 400,
        **_responses("a", "b", "c", "d"),
        "request/angle": 25,
        "request/receive": 40,
        "request/target": 300,
    },
    "MOT-M16": {
        "initial/a": 2,
        "mark": 65,
        "module_duration_ms": 250,
        **_responses("a", "b"),
        "request/depth": 80,
        "request/target": 200,
    },
    "MOT-M19": {
        "mark": 90,
        "module_duration_ms": 450,
        **_responses("a", "b", "c", "d"),
        "request/first": 195,
        "request/lane": 100,
        "request/second": 400,
    },
}


def test_unlocked_tasks_are_simulatable() -> None:
    dev = json.loads(Path("tasks/split-v1.json").read_text())["dev"]
    for task_id in _UNLOCKED:
        assert task_id in dev and task_id in RANGES and task_id not in UNRESOLVED, task_id
    assert UNRESOLVED == {}
    assert sorted(t for t in dev if t not in RANGES) == []


@pytest.mark.integration
@needs_plcworld
@pytest.mark.parametrize("task_id", sorted(_UNLOCKED))
def test_unlocked_task_accepts_an_in_range_condition(task_id: str) -> None:
    config = _config()
    values = _UNLOCKED[task_id]
    assert sorted(values) == RANGES[task_id].settable()
    built = guard.build_condition(task_id, values, config=config)
    guard.check_condition(task_id, built, config=config)
    for path in RANGES[task_id].kept_fixed():
        assert not _has(built, path)  # the task's default applies
    if "jobs" in values:
        assert [j["id"] for j in built["jobs"]] == [1, 2]
    # One field out of range is still rejected.
    first = next(p for p in sorted(values) if p.startswith("parameters/"))
    with pytest.raises(guard.ConditionRejected, match=first):
        bad = guard.build_condition(task_id, {**values, first: 99.0}, config=config)
        guard.check_condition(task_id, bad, config=config)


@pytest.mark.integration
@needs_plcworld
def test_numbered_requests_score_like_the_official_ids() -> None:
    """Request ids are kept fixed (numbered 1, 2, ...): a copy of an official condition
    with its ids renumbered must score exactly as the official one."""
    assert PLCWORLD is not None
    config = _config()
    official = guard._official_scenarios(PLCWORLD, "MOT-H01")[0]
    assert "parameters" not in official  # every response coefficient defaults to 1
    values: dict[str, Any] = {p: 1 for p in _responses("a", "b", "c", "d", "e", "f")}
    values["jobs"] = _without_ids(official)["jobs"]
    built = guard.build_condition("MOT-H01", values, config=config)
    guard.check_condition("MOT-H01", built, config=config)
    assert [j["id"] for j in built["jobs"]] != [j["id"] for j in official["jobs"]]
    program = (PLCWORLD / "submissions" / "gpt-5.5" / "repeat-01" / "MOT-H01.st").read_text()
    custom = run("MOT-H01", built, program, config=config)
    reference = run("MOT-H01", 0, program, config=config)
    assert custom.status == reference.status == "ok"
    assert custom.task_success == reference.task_success
    assert custom.safety_violation == reference.safety_violation
    assert custom.failed_rules == reference.failed_rules


@pytest.mark.integration
@needs_plcworld
def test_odd_job_count_runs_without_infra_error() -> None:
    """The request count is capped, not taken from official conditions: a count no
    official condition uses (3) must run cleanly in the real evaluator."""
    assert PLCWORLD is not None
    config = _config()
    low = _low_job("MOT-H01")
    values: dict[str, Any] = {p: 1 for p in _responses("a", "b", "c", "d", "e", "f")}
    values["jobs"] = [low, {**low, "lane": 1}, {**low, "arrival_ms": 3000}]
    built = guard.build_condition("MOT-H01", values, config=config)
    guard.check_condition("MOT-H01", built, config=config)
    program = (PLCWORLD / "submissions" / "gpt-5.5" / "repeat-01" / "MOT-H01.st").read_text()
    result = run("MOT-H01", built, program, config=config)
    assert result.status == "ok" and result.infra_reason is None
    assert guard.filter_for_agent(result)["status"] == "ran"


# ---------- conventions agreed with the PLCWorld authors on 21 Dec ----------


def test_mat_h01_release_and_exit_take_only_the_listed_values() -> None:
    rules = RANGES["MAT-H01"].rules
    for value in (0, 1, 2, 3, 4, 5, 5.0):
        assert rules["parameters/a_release_s"](value) is None, value
    for value in (-1, 0.5, 6, "1", True, None):
        assert rules["parameters/a_release_s"](value), value
    for value in (0, 10, 30, 60, 85):
        assert rules["parameters/exit_ready_s"](value) is None, value
    for value in (5, 20, 86, 100):
        assert rules["parameters/exit_ready_s"](value), value
    assert RANGES["MAT-H01"].kept_fixed() == [
        "parameters/a_feed_speed",
        "parameters/b_feed_speed",
        "parameters/cut_depths/1",
        "parameters/cut_depths/2",
        "parameters/cut_depths/3",
        "parameters/cut_depths/4",
        "parameters/probe_speed",
    ]


@pytest.mark.integration
@needs_plcworld
def test_mat_h01_kept_values_are_its_calibration_defaults() -> None:
    """Each kept field accepts exactly the task's calibration.json default."""
    assert PLCWORLD is not None
    tasks = PLCWORLD / "evaluator" / "common" / "groups" / "hard" / "runtime" / "tasks"
    path = tasks / "mat_h01_dual_machine_tending_v1" / "calibration.json"
    calibration = json.loads(path.read_text())
    rules = RANGES["MAT-H01"].rules
    for name in ("a_feed_speed", "b_feed_speed", "probe_speed"):
        assert rules[f"parameters/{name}"](calibration[name]) is None, name
        assert rules[f"parameters/{name}"](calibration[name] + 0.01), name
    for token, depths in calibration["cut_depths"].items():
        assert rules[f"parameters/cut_depths/{token}"](depths) is None, token
        assert rules[f"parameters/cut_depths/{token}"]([0.006, 0.0061]), token


def test_mat_m15_start_is_fixed_at_scan_5() -> None:
    ranges = RANGES["MAT-M15"]
    rule = ranges.rules["stimulus"]
    assert ranges.derive is not None
    for count in (2, 3):
        scenario: dict[str, Any] = {"stimulus": [{"scan": 0, "set": {"D10": count}}]}
        ranges.derive(scenario)
        assert scenario["stimulus"][1:] == start_pulse(5)
        assert rule(scenario["stimulus"]) is None
    assert rule([{"scan": 0, "set": {"D10": 4}}, *start_pulse(5)])
    assert rule([{"scan": 0, "set": {"D10": 2}}, *start_pulse(3)])


@pytest.mark.parametrize("task_id", ["MOT-M07", "MOT-M11", "MOT-M13", "MOT-M16", "MOT-M19"])
def test_motion_medium_start_and_past_count_are_kept_fixed(task_id: str) -> None:
    ranges = RANGES[task_id]
    assert ranges.derive is not None and ranges.consistency is not None
    assert "start_ms" not in ranges.settable()
    assert "past_module_count" not in ranges.settable()
    scenario: dict[str, Any] = {"start_ms": 100, "past_module_count": 6}
    ranges.derive(scenario)
    assert scenario == {"start_ms": 30, "past_module_count": 1}
    assert ranges.consistency(scenario) is None
    for changed in ({"start_ms": 100}, {"past_module_count": 0}, {"past_module_count": True}):
        problem = ranges.consistency({**scenario, **changed})
        assert problem and FIXED in problem, changed


def test_study_conventions_name_real_rules() -> None:
    from sim.ranges import STUDY_CONVENTIONS

    assert set(STUDY_CONVENTIONS) == {
        "MAT-H01", "MAT-M15", "MOT-H01", "MOT-H02", "MOT-H04", "MOT-H07", "MOT-H09",
        "MOT-H11", "MOT-M07", "MOT-M11", "MOT-M13", "MOT-M16", "MOT-M19",
    }  # fmt: skip
    for task_id, paths in STUDY_CONVENTIONS.items():
        for path, source in paths.items():
            assert path in RANGES[task_id].rules, (task_id, path)
            assert source, (task_id, path)


_CONVENTION_RUNS = ["MAT-H01", "MAT-M15", "MOT-M07", "MOT-M16", "MOT-H11"]


@pytest.mark.integration
@needs_plcworld
@pytest.mark.parametrize("task_id", _CONVENTION_RUNS)
def test_convention_condition_runs_in_the_real_evaluator(task_id: str) -> None:
    """A condition built under the 21 Dec conventions runs without an infrastructure
    error (MOT-H11 with four requests on both lanes, the new maximum)."""
    assert PLCWORLD is not None
    config = _config()
    values = dict(_UNLOCKED[task_id])
    if task_id == "MOT-H11":
        first, second = values["jobs"]
        values["jobs"] = [
            first,
            second,
            {**first, "arrival_ms": 3000},
            {**second, "arrival_ms": 4000},
        ]
    built = guard.build_condition(task_id, values, config=config)
    guard.check_condition(task_id, built, config=config)
    program = (PLCWORLD / "submissions" / "gpt-5.5" / "repeat-01" / f"{task_id}.st").read_text()
    result = run(task_id, built, program, config=config)
    assert result.status == "ok", result
