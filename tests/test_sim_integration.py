"""Integration tests: run real PLCWorld conditions through sim.run().

Skipped unless PLCWORLD_DIR points at a PLCWorld clone. They use the execution
mode from PLC_SIM_MODE (native by default). Official scenarios and GPT-5.5
programs are read from the clone at test time and never copied into this repo.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from sim import SimConfig, guard, run

FIXTURES = Path(__file__).resolve().parent / "fixtures"
_DIR = os.environ.get("PLCWORLD_DIR")
PLCWORLD = Path(_DIR).resolve() if _DIR else None

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        PLCWORLD is None or not (PLCWORLD / "evaluator" / "evaluate.py").is_file(),
        reason="PLCWORLD_DIR is not set or does not hold a PLCWorld clone",
    ),
]


def _plcworld() -> Path:
    assert PLCWORLD is not None
    return PLCWORLD


def official_scenario(task_id: str, index: int) -> dict[str, Any]:
    """Read official scenario `index` of `task_id` from the clone (test helper only)."""
    ev = _plcworld() / "evaluator"
    rows = {r["id"]: r for r in json.loads((ev / "manifest.json").read_text())["tasks"]}
    backend = rows[task_id]["backend"]
    if backend == "common":
        common = json.loads((ev / "common" / "manifest.json").read_text())
        t = {r["id"]: r for r in common["tasks"]}[task_id]
        task_dir = (
            ev
            / "common"
            / "groups"
            / t["group"]
            / "runtime"
            / t.get("legacy_package", t["package"])
        )
        rel = json.loads((task_dir / "task.json").read_text())["scenarios"][index]
        return json.loads((task_dir / rel).read_text())
    if backend == "priority":
        path = ev / "priority" / "runtime" / "engine" / "tasks" / task_id / "scenarios.json"
        return json.loads(path.read_text())[index]
    motion = json.loads((ev / "motion" / "manifest.json").read_text())
    package = {r["id"]: r for r in motion["tasks"]}[task_id]["package"]
    return json.loads((ev / "motion" / package / "scenarios.json").read_text())[index]


def gpt55_program(task_id: str) -> str:
    return (_plcworld() / "submissions" / "gpt-5.5" / "repeat-01" / f"{task_id}.st").read_text()


@pytest.fixture(scope="module")
def config() -> SimConfig:
    return SimConfig.from_env()


def _same_verdict(official_raw: dict[str, Any], custom_raw: dict[str, Any]) -> list[str]:
    """Fields that differ, ignoring the ones expected to differ for a custom copy."""
    expected = {"scenario_index", "elapsed_seconds"}
    keys = set(official_raw) | set(custom_raw)
    return sorted(k for k in keys - expected if official_raw.get(k) != custom_raw.get(k))


@pytest.mark.parametrize(
    ("task_id", "program_source"),
    [
        ("MAT-E01", "fixture"),  # common backend, Doug's own program
        ("MOT-M02", "gpt55"),  # priority backend
        ("MOT-M08", "gpt55"),  # motion backend
    ],
)
def test_official_and_exact_custom_copy_agree(
    config: SimConfig, task_id: str, program_source: str
) -> None:
    if program_source == "fixture":
        program = (FIXTURES / "mat_e01_program.st").read_text()
    else:
        program = gpt55_program(task_id)

    official = run(task_id, 0, program, config=config)
    assert official.status == "ok", official.infra_reason
    assert official.task_success is True
    assert official.safety_violation is False
    assert official.condition_kind == "official" and official.official_index == 0
    assert official.plcworld_commit
    assert official.raw is not None and official.raw["scenario_index"] == 0

    custom = run(task_id, official_scenario(task_id, 0), program, config=config)
    assert custom.status == "ok", custom.infra_reason
    assert custom.condition_kind == "custom" and custom.scenario_sha256
    assert custom.task_success == official.task_success
    assert custom.safety_violation == official.safety_violation
    assert custom.trace_sha256 == official.trace_sha256
    assert custom.first_done_scan == official.first_done_scan
    assert custom.raw is not None and custom.raw["scenario_index"] != 0
    assert _same_verdict(official.raw, custom.raw) == []


def test_malformed_custom_scenario_is_infra_error_without_retry(config: SimConfig) -> None:
    scenario = official_scenario("MOT-M02", 0)
    del scenario["start_ms"]
    r = run("MOT-M02", scenario, gpt55_program("MOT-M02"), config=config)
    assert r.status == "infra_error"
    assert r.infra_transient is False and r.attempts == 1
    assert r.infra_reason is not None and "start_ms" in r.infra_reason


def test_official_index_out_of_range_is_runner_error(config: SimConfig) -> None:
    r = run("MAT-E01", 99, "PROGRAM Main\nEND_PROGRAM\n", config=config)
    assert r.status == "infra_error" and r.attempts == 1
    assert r.infra_reason is not None and r.infra_reason.startswith("runner_exception")


def test_endless_loop_is_a_program_failure_not_infra(config: SimConfig) -> None:
    """PLCWorld's scan watchdog catches endless loops as a model error, so they count as
    failures in about a second rather than timing out as an infrastructure error."""
    program = (FIXTURES / "mat_e01_program.st").read_text()
    program = program.replace(
        "Y2 := done;", "Y2 := done;\nWHILE TRUE DO\n    done := done;\nEND_WHILE;"
    )
    result = run("MAT-E01", 0, program, config=config)
    assert result.status == "ok"
    assert result.attempts == 1
    assert result.task_success is False
    assert result.failure_reason is not None
    assert "Watchdog" in result.failure_reason


# --- I/O event summary (custom conditions only) ------------------------------------

# MAT-E01 Start is kept at the task default, scan 3 (ranges v2); only grip is set.
E01_VALUES = {"parameters/parent_parameters/grip_seconds": 0.15}
E14_VALUES = {"initial/a": 950, "initial/c": -4, "initial/c_velocity": 6}


def _shown(config: SimConfig, task_id: str, values: dict[str, Any], program: str) -> Any:
    """What the agent's simulate tool returns for this program and condition."""
    scenario = guard.build_condition(task_id, values, config=config)
    guard.check_condition(task_id, scenario, config=config)
    result = run(task_id, scenario, program, config=config)
    assert result.status == "ok", result.infra_reason
    return result, guard.filter_for_agent(result, config=config)


def test_mat_e01_events_pass_and_fail(config: SimConfig) -> None:
    program = (FIXTURES / "mat_e01_program.st").read_text()
    result, shown = _shown(config, "MAT-E01", E01_VALUES, program)
    events = shown["events"]
    assert shown["outcome"] == "passed" and shown["problems"] == []
    assert events["scans_run"] == 1600
    # The completion flag's first scan agrees with the evaluator's own first_done.
    assert events["completion_flag"] == {"address": "Y2", "first_on_scan": result.first_done_scan}
    assert events["timeline"][0] == "scan 3: Y20 first on"  # grip on the Start scan (3)
    assert events["unobserved"] == [] and events["last_change_scan"] == {"Y2": 23, "Y20": 3}
    assert events["final_values"] == {"X10": 0, "D10": 1, "Y2": 1, "Y20": 1, "X20": 1}

    early = program.replace("Y2 := done;", "Y2 := TRUE;")
    _, shown = _shown(config, "MAT-E01", E01_VALUES, early)
    assert shown["outcome"] == "failed" and shown["problems"] == ["completion_claimed_wrongly"]
    assert shown["events"]["completion_flag"]["first_on_scan"] == 0
    assert shown["events"]["timeline"][:2] == [
        "scan 0: Y2 first on (completion flag)",
        "scan 0: problem: completion_claimed_wrongly",  # the checker's scan, public name
    ]


def test_mot_e14_events_pass_and_fail(config: SimConfig) -> None:
    program = gpt55_program("MOT-E14")
    _, shown = _shown(config, "MOT-E14", E14_VALUES, program)
    events = shown["events"]
    assert shown["outcome"] == "passed"
    assert events["timeline"][0] == "scan 3: D20 first non-zero"  # X10 is held from scan 3
    # D20 went back to 0 once, then kept moving: its last change is much later.
    assert events["last_change_scan"]["D20"] > 300 and events["unobserved"] == []
    flag_scan = events["completion_flag"]["first_on_scan"]
    assert flag_scan is not None and flag_scan > 100
    assert set(events["final_values"]) == {f"D1{i}" for i in range(7)} | {"X10", "D20", "Y2"}

    # Claim the result as soon as the request arrives: premature completion.
    early = program.replace(
        "stable := active AND (ABS(D11 - D10) <= 80)", "stable := active OR (ABS(D11 - D10) <= 80)"
    )
    assert early != program
    _, shown = _shown(config, "MOT-E14", E14_VALUES, early)
    assert shown["outcome"] == "failed"
    assert shown["events"]["completion_flag"]["first_on_scan"] < 10
    text = json.dumps(shown)
    for leak in ("premature", "no_", "oracle", "trace", "plant", "axes", "scenario"):
        assert leak not in text, leak


def test_hard_task_records_every_public_address_including_dint_words(config: SimConfig) -> None:
    """MAT-H01's frames observe only 3 of its 70 public addresses; the PLC memory has all."""
    r = run("MAT-H01", official_scenario("MAT-H01", 0), gpt55_program("MAT-H01"), config=config)
    assert r.status == "ok" and r.io_summary is not None
    assert r.io_summary.unobserved == []
    assert len(r.io_summary.signals) == 70
    assert {"Y10", "Y13", "X1F", "D100", "D101"} <= set(r.io_summary.signals)


def test_official_conditions_get_no_io_summary(config: SimConfig) -> None:
    program = (FIXTURES / "mat_e01_program.st").read_text()
    official = run("MAT-E01", 0, program, config=config)
    assert official.status == "ok" and official.io_summary is None
    assert official.problem_scans == {} and "io_summary" not in (official.raw or {})


@pytest.mark.parametrize("task_id", ["MOT-M02", "MOT-M08"])  # priority, motion
def test_other_backends_give_no_io_summary(config: SimConfig, task_id: str) -> None:
    r = run(task_id, official_scenario(task_id, 0), gpt55_program(task_id), config=config)
    assert r.status == "ok" and r.io_summary is None
