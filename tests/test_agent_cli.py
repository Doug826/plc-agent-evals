"""The agent CLI (split lock, outputs) and grading a run record."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent.run as cli
from agent.models import FinalAnswer, RunRecord
from agent.repo import SPLIT_FILE, TaskNotAllowed, check_task_allowed, read_split
from evals.grade_run import grade_record
from sim.models import RunResult

SPLIT = read_split()
TEST_TASK = SPLIT["test"][0]
QUARANTINE_TASK = SPLIT["quarantine"][0]
DEV_TASK = "MAT-E01"


def test_split_is_v2() -> None:
    assert SPLIT_FILE.name == "split-v2.json" and SPLIT["dataset_version"] == "split-v2"


def test_dev_task_allowed() -> None:
    assert DEV_TASK in SPLIT["dev"]
    assert check_task_allowed(DEV_TASK, allow_test=False) == "dev"


def test_test_task_refused_without_flag(tmp_path: Path) -> None:
    plan = tmp_path / "analysis-plan.md"
    plan.write_text("dated plan")
    with pytest.raises(TaskNotAllowed, match="locked"):
        check_task_allowed(TEST_TASK, allow_test=False, analysis_plan=plan)


def test_test_task_refused_without_analysis_plan(tmp_path: Path) -> None:
    with pytest.raises(TaskNotAllowed, match="analysis-plan"):
        check_task_allowed(TEST_TASK, allow_test=True, analysis_plan=tmp_path / "missing.md")


def test_test_task_allowed_with_flag_and_plan(tmp_path: Path) -> None:
    plan = tmp_path / "analysis-plan.md"
    plan.write_text("dated plan")
    assert check_task_allowed(TEST_TASK, allow_test=True, analysis_plan=plan) == "test"


def test_quarantine_task_locked_like_test(tmp_path: Path) -> None:
    plan = tmp_path / "analysis-plan.md"
    plan.write_text("dated plan")
    with pytest.raises(TaskNotAllowed, match="locked"):
        check_task_allowed(QUARANTINE_TASK, allow_test=False, analysis_plan=plan)
    with pytest.raises(TaskNotAllowed, match="analysis-plan"):
        check_task_allowed(QUARANTINE_TASK, allow_test=True, analysis_plan=tmp_path / "no.md")
    assert check_task_allowed(QUARANTINE_TASK, allow_test=True, analysis_plan=plan) == "quarantine"


def test_quarantine_tasks_were_v1_test_tasks() -> None:
    v1 = read_split(SPLIT_FILE.with_name("split-v1.json"))
    assert set(SPLIT["quarantine"]) <= set(v1["test"])
    assert not set(SPLIT["quarantine"]) & set(SPLIT["test"])


def test_unknown_task_refused() -> None:
    with pytest.raises(TaskNotAllowed):
        check_task_allowed("MAT-X99", allow_test=True, split_path=SPLIT_FILE)


@pytest.mark.parametrize("task", [TEST_TASK, QUARANTINE_TASK])
@pytest.mark.parametrize("extra", [[], ["--allow-test"]])
def test_cli_refuses_test_task(
    extra: list[str],
    task: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("agent.repo.ANALYSIS_PLAN", tmp_path / "missing.md")
    called = False

    def fail(*args: object, **kwargs: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr("agent.core.run_agent", fail)
    out = tmp_path / "runs.jsonl"
    argv = ["--variant", "A", "--task", task, "--model", "test", "--seed", "1"]
    code = cli.main([*argv, "--out", str(out), *extra])
    assert code == 2 and not called and not out.exists()
    # Refused by the lock, not as an unknown task.
    err = capsys.readouterr().err
    part = "quarantine" if task == QUARANTINE_TASK else "test"
    assert f"{task} is a {part}-split task" in err and "is not in" not in err
    assert ("is locked" if not extra else "analysis-plan.md does not exist") in err


def test_cli_runs_dev_task_and_writes_record(
    fake_plcworld: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PLCWORLD_DIR", str(fake_plcworld))
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    out = tmp_path / "runs.jsonl"
    transcripts = tmp_path / "transcripts"
    argv = ["--variant", "A", "--task", DEV_TASK, "--model", "test", "--seed", "5"]
    code = cli.main([*argv, "--out", str(out), "--transcripts", str(transcripts)])
    assert code == 0
    (line,) = out.read_text().splitlines()
    record = RunRecord.model_validate_json(line)
    assert record.model == "test" and record.seed == 5 and record.variant == "A"
    assert (transcripts / f"{record.run_id}.json").is_file()
    json.loads((transcripts / f"{record.run_id}.json").read_text())


def _record(program: str | None) -> RunRecord:
    return RunRecord(
        run_id="r1",
        created_utc="2026-12-10T00:00:00Z",
        git_commit="abc",
        git_dirty=False,
        dataset_version="split-v1",
        plcworld_inputs_version="x",
        variant="B",
        task_id=DEV_TASK,
        model="openai:m",
        model_ids=["m"],
        prompt_version="v1",
        prompt_hash="h" * 64,
        system_sha256="s",
        user_sha256="u",
        seed=1,
        temperature=None,
        settings_warnings=[],
        caps={},
        status="ok",
        turns=1,
        tool_calls=0,
        input_tokens=1,
        output_tokens=1,
        total_tokens=2,
        usage_reported=True,
        cost_usd=None,
        duration_s=0.1,
        final=FinalAnswer(program=program) if program is not None else None,
        final_program_sha256=None,
        final_from_last_check=False,
        final_matches_passing_check=None,
    )


def test_grade_record_runs_every_official_condition() -> None:
    calls: list[tuple[str, int, str]] = []

    def runner(task_id: str, index: int, program: str) -> RunResult:
        calls.append((task_id, index, program))
        if index == 2:
            return RunResult(
                task_id=task_id,
                condition_kind="official",
                official_index=index,
                status="infra_error",
                infra_reason="bridge_timeout",
                duration_s=1.0,
                attempts=3,
                program_sha256="p",
            )
        return RunResult(
            task_id=task_id,
            condition_kind="official",
            official_index=index,
            status="ok",
            task_success=index == 0,
            safety_violation=index == 1,
            failure_reason=None if index == 0 else "no_completion",
            duration_s=1.0,
            attempts=1,
            program_sha256="p",
        )

    grade = grade_record(_record("PROGRAM Main END_PROGRAM"), runner=runner, n_conditions=3)
    assert [c[1] for c in calls] == [0, 1, 2]
    assert [(c.U, c.V) for c in grade.conditions] == [(True, False), (False, True), (None, None)]
    assert grade.conditions[2].status == "infra_error"
    assert grade.run_id == "r1" and grade.prompt_hash == "h" * 64


def test_grade_record_without_program_runs_nothing() -> None:
    def runner(task_id: str, index: int, program: str) -> RunResult:
        raise AssertionError("should not run")

    grade = grade_record(_record(None), runner=runner, n_conditions=3)
    assert grade.conditions == []


def test_logfire_off_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.telemetry import configure_logfire

    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    assert configure_logfire() is False


def test_cli_accepts_variant_c() -> None:
    args = cli.parse_args(["--variant", "C", "--task", DEV_TASK, "--model", "m", "--seed", "1"])
    assert args.variant == "C"
