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

from sim import SimConfig, guard, run
from sim.cache import cache_key
from sim.models import RunResult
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
    assert rule([5, 2]) and rule([1, 5]) and rule([2]) and rule("2,5")


_H11_JOB = {"lane": 0, "target": 90, "aux": 700, "arrival_ms": 40, "deadline_ms": 180000}


def _jobs(task_id: str, *jobs: dict[str, Any]) -> list[dict[str, Any]]:
    """Agent-written requests, numbered and completed by the task's derive hook."""
    derive = RANGES[task_id].derive
    assert derive is not None
    scenario: dict[str, Any] = {"jobs": [dict(j) for j in jobs]}
    derive(scenario)
    return scenario["jobs"]


@pytest.mark.parametrize("task_id", ["MOT-H02", "MOT-H04", "MOT-H07", "MOT-H09", "MOT-H11"])
def test_jobs_rule_bounds_each_request(task_id: str) -> None:
    rule = RANGES[task_id].rules["jobs"]
    a = {**_H11_JOB, "cancel_after_ms": 0}
    b = {**a, "lane": 1, "target": 180, "arrival_ms": 10000}
    built = _jobs(task_id, a, b)
    assert [j["id"] for j in built] == [1, 2] and all(j["record"] is None for j in built)
    assert rule(built) is None
    assert rule(_jobs(task_id, a, b, {**a, "arrival_ms": 8000}, b)) is None  # four requests
    for bad in (
        {"lane": 2},
        {"lane": 0.5},
        {"target": 89},
        {"target": 181},
        {"aux": 701},
        {"arrival_ms": 39},
        {"arrival_ms": 10001},
        {"deadline_ms": 64999},
        {"deadline_ms": 270001},
        {"cancel_after_ms": 1},
    ):
        problem = rule(_jobs(task_id, {**a, **bad}, b))
        assert problem and problem.startswith("each request's"), (bad, problem)
    assert rule(_jobs(task_id, a)) and rule(_jobs(task_id, a, b, a))  # length kept
    assert rule(_jobs(task_id, {**a, "extra": 1}, b))
    assert rule(_jobs(task_id, {k: v for k, v in a.items() if k != "aux"}, b))
    assert rule([{**built[0], "record": 3}, built[1]])  # record is fixed
    assert rule([built[0], {**built[1], "id": 1}])  # ids distinct
    # Requests on one lane are taken in list order, so they arrive in that order.
    late_first = _jobs(task_id, {**a, "arrival_ms": 5000}, b, a, b)
    assert rule(late_first) == "requests on the same lane must be listed in order of arrival_ms"


def test_mot_h01_jobs_have_no_cancel_or_record() -> None:
    rule = RANGES["MOT-H01"].rules["jobs"]
    a = {"lane": 0, "target": 90, "aux": 690, "arrival_ms": 50, "deadline_ms": 90000}
    built = _jobs("MOT-H01", a, {**a, "lane": 1, "aux": 710, "arrival_ms": 8000})
    assert rule(built) is None and set(built[0]) == {"id", *a}
    assert rule(_jobs("MOT-H01", a, {**a, "deadline_ms": 180000}))
    assert rule(_jobs("MOT-H01", a, {**a, "cancel_after_ms": 0}))


def test_mot_h11_urgent_request_not_trapped_behind_its_lane() -> None:
    consistency = RANGES["MOT-H11"].consistency
    assert consistency is not None
    a = {**_H11_JOB, "cancel_after_ms": 0}
    urgent = {**a, "arrival_ms": 5000, "deadline_ms": 65000}  # due at 70000
    # Behind a request on its own lane that is due later (180040): trapped.
    assert consistency({"jobs": _jobs("MOT-H11", a, {**a, "lane": 1}, urgent, {**a, "lane": 1})})
    # The urgent request first on its lane, or on the other lane: allowed.
    assert consistency({"jobs": _jobs("MOT-H11", {**urgent, "arrival_ms": 40}, a)}) is None
    assert consistency({"jobs": _jobs("MOT-H11", a, {**urgent, "lane": 1})}) is None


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


def _differs_from_fixed(task_id: str, official: dict[str, Any]) -> bool:
    """True if the official's kept-fixed field differs from what build_condition fills:
    a Start scan other than the default 3, or a FixedAtDefault field it rejects."""
    path = _KEPT_FIXED_DIFFERS[task_id][0]
    if not _has(official, path):
        return False
    if path == "parameters/start_scan":
        return _get(official, path) != 3
    return RANGES[task_id].rules[path](_get(official, path)) is not None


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
}


def test_unlocked_tasks_are_simulatable() -> None:
    dev = json.loads(Path("tasks/split-v1.json").read_text())["dev"]
    for task_id in _UNLOCKED:
        assert task_id in dev and task_id in RANGES and task_id not in UNRESOLVED, task_id
    assert sorted(t for t in dev if t in UNRESOLVED) == [
        "MAT-H01",
        "MAT-M15",
        "MOT-M07",
        "MOT-M11",
        "MOT-M13",
        "MOT-M16",
        "MOT-M19",
    ]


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
