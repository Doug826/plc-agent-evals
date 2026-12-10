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
from sim.ranges import RANGES, checked_by_consistency, number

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
        lambda: cache_key("prog", "MAT-E01", 0, plcworld_version=V, dataset_version="v2"),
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


@pytest.mark.integration
@needs_plcworld
@pytest.mark.parametrize("task_id", sorted(RANGES))
def test_rebuilding_each_official_from_its_values_gives_it_back(task_id: str) -> None:
    """build_condition must reproduce an official condition exactly (id aside) from
    just its settable values, or the fixed fields or the derive hook are wrong."""
    assert PLCWORLD is not None
    config = _config()
    for official in guard._official_scenarios(PLCWORLD, task_id):
        values = {p: _get(official, p) for p in RANGES[task_id].settable()}
        built = guard.build_condition(task_id, values, config=config)
        assert built == {**official, "id": guard.NEUTRAL_ID}
        guard.check_condition(task_id, built, config=config)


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
