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
    assert mat.settable() == ["parameters/parent_parameters/grip_seconds", "parameters/start_scan"]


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
    """
    assert PLCWORLD is not None
    config = _config()
    settable = RANGES[task_id].settable()
    for official in guard._official_scenarios(PLCWORLD, task_id):
        as_neutral = {**official, "id": guard.NEUTRAL_ID}
        if not all(_has(official, p) for p in settable):
            guard.check_condition(task_id, as_neutral, config=config)
            continue
        values = {p: _get(official, p) for p in settable}
        built = guard.build_condition(task_id, values, config=config)
        assert built == as_neutral
        guard.check_condition(task_id, built, config=config)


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
    with pytest.raises(guard.ConditionRejected, match="Missing"):
        guard.build_condition("MAT-E01", {"parameters/start_scan": 3}, config=config)
    with pytest.raises(guard.ConditionRejected, match="Cannot set"):
        guard.build_condition(
            "MAT-E01",
            {
                "parameters/parent_parameters/grip_seconds": 0.1,
                "parameters/start_scan": 3,
                "parameters/buffer_min": 0,
            },
            config=config,
        )
    built = guard.build_condition(
        "MAT-E01",
        {"parameters/parent_parameters/grip_seconds": 0.3, "parameters/start_scan": 3},
        config=config,
    )
    with pytest.raises(guard.ConditionRejected, match="0.1 to 0.2"):
        guard.check_condition("MAT-E01", built, config=config)


@pytest.mark.integration
@needs_plcworld
def test_built_copy_scores_exactly_like_the_official_run() -> None:
    config = _config()
    program = (Path(__file__).parent / "fixtures" / "mat_e01_program.st").read_text()
    built = guard.build_condition(
        "MAT-E01",
        {"parameters/parent_parameters/grip_seconds": 0.2, "parameters/start_scan": 3},
        config=config,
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
