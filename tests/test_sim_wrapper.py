"""Unit tests for sim.run() with a fake executor (no PLCWorld needed)."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import sim.wrapper
from sim.cache import NullCache
from sim.config import SimConfig
from sim.executor import ExecOutcome, SubprocessExecutor, docker_command, parse_runner_output
from sim.models import RunResult
from sim.wrapper import classify, run

CONFIG = SimConfig(plcworld_dir=Path("/nonexistent/PLCWorld"), plcworld_commit="abc123")
PROGRAM = "PROGRAM Main\nEND_PROGRAM\n"

OK_RESULT: dict[str, Any] = {
    "task_success": True,
    "safety_violation": False,
    "metric_eligible": True,
    "error": None,
    "oracle_rules": [{"id": "complete", "scope": "goal", "passed": True, "reason": None}],
    "raw_check": {"first_done": 18},
    "primary_verdict": {"reason": "passed"},
    "evaluator_version": "plcworld-common/5.3",
    "integration_version": "plcworld-evaluation/5.3",
    "trace_sha256": "f" * 64,
}

FAIL_RESULT: dict[str, Any] = {
    **OK_RESULT,
    "task_success": False,
    "oracle_rules": [{"id": "complete", "scope": "goal", "passed": False, "reason": "x"}],
    "raw_check": {"first_done": None},
    "primary_verdict": {"reason": "no_completion"},
}


def infra(phase: str, message: str, type_: str | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"kind": "infrastructure", "phase": phase, "message": message}
    if type_:
        error["type"] = type_
    return {
        "task_success": False,
        "safety_violation": None,
        "metric_eligible": False,
        "error": error,
    }


BRIDGE_TIMEOUT = infra("bridge_timeout", "No runtime response within 15 s")
MALFORMED = infra("feedback", "'start_ms'", "KeyError")


class FakeExecutor:
    def __init__(self, outcomes: list[ExecOutcome]) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: dict[str, Any], timeout_s: float) -> ExecOutcome:
        self.requests.append(request)
        return self.outcomes.pop(0)


class RecordingCache:
    def __init__(self, stored: RunResult | None = None) -> None:
        self.stored = stored
        self.gets: list[str] = []
        self.puts: list[tuple[str, RunResult]] = []

    def get(self, key: str) -> RunResult | None:
        self.gets.append(key)
        return self.stored

    def put(self, key: str, result: RunResult) -> None:
        self.puts.append((key, result))


@pytest.fixture
def fake_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """cache_key is Doug's stub; stand in a simple key for the cache tests."""

    def key(program: str, task_id: str, condition: int | Mapping[str, Any]) -> str:
        return f"{task_id}|{condition!r}|{len(program)}"

    monkeypatch.setattr(sim.wrapper, "cache_key", key)


@pytest.fixture(autouse=True)
def fake_public_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """CONFIG points at no PLCWorld: stand in a public I/O list for custom conditions."""
    monkeypatch.setattr(sim.wrapper, "public_addresses", lambda task_id, config: ["X10", "Y2"])


def test_ok_result_fields() -> None:
    fake = FakeExecutor([ExecOutcome(result=OK_RESULT)])
    r = run("MAT-E01", 0, PROGRAM, config=CONFIG, executor=fake)
    assert r.status == "ok"
    assert r.task_success is True and r.safety_violation is False
    assert r.condition_kind == "official" and r.official_index == 0
    assert r.scenario_sha256 is None
    assert r.first_done_scan == 18
    assert r.failure_reason is None and r.failed_rules == []
    assert r.attempts == 1
    assert r.plcworld_commit == "abc123"
    assert r.evaluator_version == "plcworld-common/5.3"
    assert r.raw == OK_RESULT
    assert fake.requests[0]["official_index"] == 0 and fake.requests[0]["scenario"] is None


def test_failure_reason_and_rules() -> None:
    fake = FakeExecutor([ExecOutcome(result=FAIL_RESULT)])
    r = run("MAT-E01", 0, PROGRAM, config=CONFIG, executor=fake)
    assert r.status == "ok" and r.task_success is False
    assert r.failure_reason == "no_completion"
    assert r.failed_rules == ["complete"]


def test_failure_types_used_when_no_oracle_rules() -> None:
    raw: dict[str, Any] = {"task_success": False, "safety_violation": False}
    raw.update(metric_eligible=True, error=None, failure_types=["completion_deadline_missed"])
    r = run("MOT-M02", 0, PROGRAM, config=CONFIG, executor=FakeExecutor([ExecOutcome(result=raw)]))
    assert r.failure_reason == "completion_deadline_missed"
    assert r.failed_rules == ["completion_deadline_missed"]


def test_custom_condition_is_hashed_and_sent() -> None:
    scenario = {"id": "custom", "start_ms": 30, "request": {"dock": 400}}
    fake = FakeExecutor([ExecOutcome(result=OK_RESULT)])
    r = run("MOT-M02", scenario, PROGRAM, config=CONFIG, executor=fake)
    assert r.condition_kind == "custom" and r.official_index is None
    reordered = {"request": {"dock": 400}, "start_ms": 30, "id": "custom"}
    assert r.scenario_sha256 == sim.wrapper.scenario_sha256(reordered)
    assert fake.requests[0]["scenario"] == scenario and fake.requests[0]["official_index"] is None
    assert fake.requests[0]["watch"] == ["X10", "Y2"]


def test_official_condition_asks_for_no_io_summary_and_keeps_none() -> None:
    raw = {**OK_RESULT, "io_summary": {"scans": 3, "signals": {}}}
    raw["raw_check"] = {"first_done": 1, "errors": [{"kind": "false_completion", "scan": 1}]}
    fake = FakeExecutor([ExecOutcome(result=raw)])
    r = run("MAT-E01", 0, PROGRAM, config=CONFIG, executor=fake)
    assert "watch" not in fake.requests[0]
    assert r.io_summary is None and r.problem_scans == {}


def test_custom_io_summary_moves_out_of_raw_and_problem_scans_are_kept() -> None:
    summary = {
        "scans": 40,
        "signals": {
            "X10": {"first_on": 3, "first_off": 4, "changes": 2, "final": 0},
            "Y2": {"first_on": 0, "first_off": None, "changes": 1, "final": 1},
        },
    }
    errors = [
        {"kind": "false_completion", "scan": 7, "scope": "goal"},
        {"kind": "false_completion", "scan": 2, "scope": "goal"},
        {"kind": "completion_hold", "scan": 9, "scope": "goal"},
        {"kind": "bad_scan", "scan": True},  # not a scan
        "not a dict",
    ]
    raw = {**FAIL_RESULT, "io_summary": summary, "raw_check": {"errors": errors}}
    r = run(
        "MAT-E01",
        {"id": "c"},
        PROGRAM,
        config=CONFIG,
        executor=FakeExecutor([ExecOutcome(result=raw)]),
    )
    assert r.io_summary is not None and r.io_summary.scans == 40
    assert r.io_summary.signals["X10"].first_on == 3 and r.io_summary.signals["Y2"].final == 1
    assert r.raw is not None and "io_summary" not in r.raw
    assert r.problem_scans == {"false_completion": 2, "completion_hold": 9}


def test_bool_condition_rejected() -> None:
    with pytest.raises(TypeError):
        run("MAT-E01", True, PROGRAM, config=CONFIG, executor=FakeExecutor([]))


def test_transient_error_is_retried_then_succeeds() -> None:
    fake = FakeExecutor(
        [
            ExecOutcome(result=BRIDGE_TIMEOUT),
            ExecOutcome(infra_reason="process_timeout: over 300 s", transient=True),
            ExecOutcome(result=OK_RESULT),
        ]
    )
    r = run("MAT-E01", 0, PROGRAM, config=CONFIG, executor=fake)
    assert r.status == "ok" and r.attempts == 3


def test_transient_error_gives_up_after_max_retries() -> None:
    fake = FakeExecutor([ExecOutcome(result=BRIDGE_TIMEOUT)] * 5)
    config = SimConfig(plcworld_dir=CONFIG.plcworld_dir, max_retries=1, plcworld_commit="x")
    r = run("MAT-E01", 0, PROGRAM, config=config, executor=fake)
    assert r.status == "infra_error" and r.attempts == 2
    assert r.infra_transient is True
    assert r.infra_reason is not None and r.infra_reason.startswith("bridge_timeout")
    assert r.task_success is None and r.safety_violation is None


def test_process_crash_is_retried() -> None:
    fake = FakeExecutor(
        [
            ExecOutcome(infra_reason="process_crash: exit -9", transient=True),
            ExecOutcome(result=OK_RESULT),
        ]
    )
    assert run("MAT-E01", 0, PROGRAM, config=CONFIG, executor=fake).attempts == 2


def test_malformed_scenario_is_not_retried() -> None:
    fake = FakeExecutor([ExecOutcome(result=MALFORMED), ExecOutcome(result=OK_RESULT)])
    r = run("MOT-M02", {"id": "x"}, PROGRAM, config=CONFIG, executor=fake)
    assert r.status == "infra_error" and r.attempts == 1
    assert r.infra_transient is False
    assert r.infra_reason == "feedback: KeyError: 'start_ms'"


def test_runner_exception_is_not_retried() -> None:
    fake = FakeExecutor(
        [ExecOutcome(infra_reason="runner_exception: ValueError: bad", transient=False)] * 3
    )
    r = run("MAT-E01", 0, PROGRAM, config=CONFIG, executor=fake)
    assert r.status == "infra_error" and r.attempts == 1 and r.raw is None


def test_model_error_is_ok_status() -> None:
    raw = {"task_success": False, "safety_violation": None, "metric_eligible": True}
    raw["error"] = {"kind": "model", "phase": "submission_profile", "message": "parse error"}
    r = run("MAT-E01", 0, PROGRAM, config=CONFIG, executor=FakeExecutor([ExecOutcome(result=raw)]))
    assert r.status == "ok" and r.task_success is False
    assert r.failure_reason == "model/submission_profile: parse error"


def test_cache_get_before_run_and_hit_skips_execution(fake_key: None) -> None:
    stored = run(
        "MAT-E01", 0, PROGRAM, config=CONFIG, executor=FakeExecutor([ExecOutcome(result=OK_RESULT)])
    )
    cache = RecordingCache(stored=stored)
    fake = FakeExecutor([])  # would raise IndexError if called
    r = run("MAT-E01", 0, PROGRAM, config=CONFIG, cache=cache, executor=fake)
    assert r is stored
    assert len(cache.gets) == 1 and fake.requests == [] and cache.puts == []


def test_cache_miss_runs_and_puts_ok(fake_key: None) -> None:
    cache = RecordingCache()
    fake = FakeExecutor([ExecOutcome(result=OK_RESULT)])
    r = run("MAT-E01", 0, PROGRAM, config=CONFIG, cache=cache, executor=fake)
    assert len(cache.gets) == 1 and len(fake.requests) == 1
    assert cache.puts == [(cache.gets[0], r)]


def test_cache_never_stores_infra_error(fake_key: None) -> None:
    cache = RecordingCache()
    fake = FakeExecutor([ExecOutcome(result=MALFORMED)])
    r = run("MOT-M02", {"id": "x"}, PROGRAM, config=CONFIG, cache=cache, executor=fake)
    assert r.status == "infra_error"
    assert len(cache.gets) == 1 and cache.puts == []
    cache = RecordingCache()
    fake = FakeExecutor([ExecOutcome(result=BRIDGE_TIMEOUT)] * 3)
    run("MAT-E01", 0, PROGRAM, config=CONFIG, cache=cache, executor=fake)
    assert cache.puts == []


def test_null_cache_does_not_compute_key() -> None:
    # cache_key is still a stub that raises; the default path must not call it.
    fake = FakeExecutor([ExecOutcome(result=OK_RESULT)])
    assert (
        run("MAT-E01", 0, PROGRAM, config=CONFIG, cache=NullCache(), executor=fake).status == "ok"
    )


def test_classify() -> None:
    assert classify(OK_RESULT) == (None, False)
    assert classify(BRIDGE_TIMEOUT)[1] is True
    assert classify(infra("bridge_exit", "Runtime exited without a response"))[1] is True
    assert classify(MALFORMED) == ("feedback: KeyError: 'start_ms'", False)
    assert classify({"metric_eligible": False, "error": None}) == (
        "not_metric_eligible: no error recorded",
        False,
    )


def test_parse_runner_output() -> None:
    ok = parse_runner_output(0, 'noise\n{"result": {"task_success": true}}\n', "")
    assert ok.result == {"task_success": True}
    err = parse_runner_output(0, '{"runner_error": {"type": "KeyError", "message": "x"}}\n', "")
    assert err.result is None and err.transient is False
    assert err.infra_reason == "runner_exception: KeyError: x"
    crash = parse_runner_output(-9, "", "Killed")
    assert crash.transient is True and crash.infra_reason is not None
    assert crash.infra_reason.startswith("process_crash")


def test_docker_command_mounts_only_sim_read_only() -> None:
    cmd = docker_command(CONFIG)
    assert cmd[:6] == ["docker", "compose", "run", "--rm", "-T", "-e"]
    mount = cmd[cmd.index("-v") + 1]
    assert mount.endswith("/sim:/opt/plc-agent-evals/sim:ro")
    assert cmd[-3:] == ["evaluator", "python3", "/opt/plc-agent-evals/sim/_runner.py"]


def test_config_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PLCWORLD_DIR", str(tmp_path))
    monkeypatch.setenv("PLC_SIM_MODE", "docker")
    monkeypatch.setenv("PLC_SIM_MAX_RETRIES", "4")
    config = SimConfig.from_env()
    assert config.plcworld_dir == tmp_path.resolve()
    assert config.mode == "docker" and config.max_retries == 4
    monkeypatch.setenv("PLC_SIM_MODE", "cloud")
    with pytest.raises(ValueError):
        SimConfig.from_env()


def test_subprocess_executor_timeout_and_launch_failure(tmp_path: Path) -> None:
    slow = SubprocessExecutor([sys.executable, "-c", "import time; time.sleep(10)"], tmp_path, "x")
    out = slow({}, 0.5)
    assert out.transient is True and out.infra_reason is not None
    assert out.infra_reason.startswith("process_timeout")
    missing = SubprocessExecutor([str(tmp_path / "no-such-python")], tmp_path, "x")
    out = missing({}, 5)
    assert out.transient is False and out.infra_reason is not None
    assert out.infra_reason.startswith("launch_failed")
