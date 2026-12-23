"""The cost/quality pilot (agent.pilot): plan, estimate, stop rules, resume, summary.

Offline: runs use fake runners or pydantic-ai's TestModel, grading uses a fake grader.
"""

from __future__ import annotations

import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models.test import TestModel

import agent.pilot as pilot
from agent.config import AgentCaps, ModelPrice, TokenUsage
from agent.core import run_agent
from agent.models import CheckCall, ConditionGrade, FinalAnswer, GradeRecord, RunRecord
from agent.repo import TaskNotAllowed, read_split

SPLIT = read_split()
TEST_TASK = SPLIT["test"][0]
GOOD = "PROGRAM Main\nVAR\n    X10 : BOOL;\nEND_VAR\nEND_PROGRAM\n"
PRICES = {"p:cheap": ModelPrice(Decimal("1"), Decimal("5"))}
CAPS = AgentCaps(max_model_requests=4, max_repairs=2, max_output_tokens=1000, max_total_tokens=None)


def _chars(task_id: str, variant: Any) -> int:
    return 4000  # 1000 tokens typical, 1333 worst


def fake_record(
    *,
    model: str = "p:cheap",
    effort: Any = "low",
    variant: Any = "A",
    task: str = "MAT-E01",
    seed: int = 1,
    status: Any = "ok",
    tokens: tuple[int, int] = (1000, 500),
    cost: str | None = "0.01",
    duration: float = 2.0,
    program: str | None = GOOD,
    checks: list[CheckCall] | None = None,
    reasoning: int = 0,
) -> RunRecord:
    return RunRecord(
        run_id=uuid.uuid4().hex,
        created_utc="2026-12-11T00:00:00Z",
        git_commit=None,
        git_dirty=None,
        dataset_version="split-v1",
        plcworld_inputs_version="x",
        variant=variant,
        task_id=task,
        model=model,
        model_ids=[],
        prompt_version="v1",
        prompt_hash="h" * 64,
        system_sha256="s",
        user_sha256="u",
        seed=seed,
        temperature=None,
        effort=effort,
        settings_warnings=[],
        caps={},
        status=status,
        turns=1,
        tool_calls=len(checks or []),
        checks=checks or [],
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        total_tokens=sum(tokens),
        reasoning_tokens=reasoning,
        usage_reported=True,
        cost_usd=Decimal(cost) if cost is not None else None,
        duration_s=duration,
        final=FinalAnswer(program=program) if program is not None else None,
        final_program_sha256=None,
        final_from_last_check=False,
        final_matches_passing_check=None,
    )


def fake_grade(record: RunRecord, results: list[tuple[bool | None, bool | None]]) -> GradeRecord:
    return GradeRecord(
        run_id=record.run_id,
        task_id=record.task_id,
        variant=record.variant,
        model=record.model,
        seed=record.seed,
        prompt_hash=record.prompt_hash,
        dataset_version=record.dataset_version,
        final_program_sha256=None,
        plcworld_commit=None,
        git_commit=None,
        graded_utc="2026-12-11T00:00:00Z",
        conditions=[
            ConditionGrade(
                official_index=i,
                status="ok" if u is not None else "infra_error",
                U=u,
                V=v,
                duration_s=1.0,
            )
            for i, (u, v) in enumerate(results)
        ],
    )


class FakeRunner:
    def __init__(self, statuses: list[str] | None = None) -> None:
        self.calls: list[pilot.PlannedRun] = []
        self.statuses = list(statuses or [])

    def __call__(self, run: pilot.PlannedRun) -> tuple[RunRecord, list[Any]]:
        self.calls.append(run)
        status = self.statuses.pop(0) if self.statuses else "ok"
        quota = status == "quota"
        status = "model_error" if quota else status
        record = fake_record(
            model=run.model,
            effort=run.effort,
            variant=run.variant,
            task=run.task_id,
            seed=run.seed,
            status=status,
            program=None if status == "model_error" else GOOD,
        )
        if quota:
            record = record.model_copy(update={"error": "ModelQuotaExceededError (HTTP 429)"})
        return record, []


class FakeGrader:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, record: RunRecord) -> GradeRecord:
        self.calls.append(record.run_id)
        if record.final is None:
            return fake_grade(record, [])
        return fake_grade(record, [(True, False), (False, False), (True, True)])


def _main(tmp_path: Path, *extra: str, runner: Any = None, grader: Any = None) -> int:
    argv = ["--models", "p:cheap", "--efforts", "low", "--variants", "A", "B"]
    argv += ["--tasks", "MAT-E01", "MOT-E03", "--out-dir", str(tmp_path), *extra]
    return pilot.main(
        argv,
        runner=runner or FakeRunner(),
        grader=grader or FakeGrader(),
        chars=_chars,
        n_conditions=lambda t: 3,
        prices=PRICES,
        caps=CAPS,
    )


# --- tasks --------------------------------------------------------------------


def test_pilot_tasks_are_dev_and_balanced() -> None:
    tasks = pilot.PILOT_TASKS
    assert len(tasks) == len(set(tasks)) == 10
    assert pilot.check_dev_tasks(tasks) == list(tasks)
    tiers = [t.split("-")[1][0] for t in tasks]
    assert tiers.count("E") == 4 and tiers.count("M") == 4 and tiers.count("H") == 2
    assert {t[:3] for t in tasks} == {"MAT", "MOT"}
    for tier in "EMH":
        assert {t[:3] for t in tasks if t.split("-")[1][0] == tier} == {"MAT", "MOT"}


def test_test_tasks_refused() -> None:
    with pytest.raises(TaskNotAllowed, match="test-split"):
        pilot.check_dev_tasks(["MAT-E01", TEST_TASK])
    with pytest.raises(TaskNotAllowed):
        pilot.check_dev_tasks(["MAT-X99"])


def test_quarantine_tasks_refused() -> None:
    for task in SPLIT["quarantine"]:
        with pytest.raises(TaskNotAllowed, match="quarantine"):
            pilot.check_dev_tasks(["MAT-E01", task])
    assert not set(pilot.DEV_TASKS) & set(SPLIT["quarantine"])


def test_cli_refuses_test_task_before_anything(tmp_path: Path) -> None:
    runner = FakeRunner()
    argv = ["--tasks", "MAT-E01", TEST_TASK, "--out-dir", str(tmp_path)]
    code = pilot.main(argv, runner=runner, chars=_chars, prices=PRICES)
    assert code == 2 and runner.calls == [] and not (tmp_path / "runs.jsonl").exists()


def test_hard_preset() -> None:
    hard = pilot.PRESETS["hard"]
    tasks = hard.tasks
    assert len(tasks) == len(set(tasks)) == 8
    assert pilot.check_dev_tasks(tasks) == list(tasks)
    gpt55_zero = {"MAT-H01", "MAT-H05", "MAT-H06", "MAT-H07", "MOT-H02", "MOT-H04",
                  "MOT-H09", "MOT-H11", "MOT-M04", "MOT-M13", "MOT-M19"}  # fmt: skip
    assert set(tasks) <= gpt55_zero
    assert {t[:3] for t in tasks} == {"MAT", "MOT"}
    assert sum(t.split("-")[1][0] == "M" for t in tasks) >= 2
    assert set(hard.grade_seconds) == set(tasks)
    assert hard.efforts == ("medium",)
    assert "anthropic:claude-sonnet-5-5" in hard.models and len(hard.models) == 3
    assert hard.caps.max_output_tokens == 32768
    assert (hard.caps.max_model_requests, hard.caps.max_repairs) == (4, 2)
    assert hard.caps.max_total_tokens is not None and hard.caps.max_total_tokens > 2 * 32768
    assert hard.out_dir != pilot.PRESETS["pilot1"].out_dir
    plan = pilot.make_plan(hard.models, hard.efforts, ("A", "B"), tasks, 1)
    assert len(plan) == 48
    from agent.config import PRICES as REAL_PRICES

    assert all(m in REAL_PRICES for m in hard.models)


def test_hard_preset_cli_defaults(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prices = {m: ModelPrice(Decimal("1"), Decimal("5")) for m in pilot.HARD_MODELS}
    argv = ["--preset", "hard", "--dry-run", "--out-dir", str(tmp_path)]
    assert pilot.main(argv, runner=FakeRunner(), chars=_chars, prices=prices) == 0
    captured = capsys.readouterr()
    out = captured.out
    assert "a real run would stop" in captured.err  # worst case over the default $8
    assert "Preset: hard" in out and "= 48 runs" in out and "Expected grading time" in out
    assert "32768 output tokens" in out
    args = pilot.parse_args(["--preset", "hard"])
    assert args.out_dir == pilot.REPO_ROOT / "results" / "pilot-hard"
    assert args.grade_jobs == 2 and args.max_usd == 8.0


def test_default_plan_is_80_runs() -> None:
    plan = pilot.make_plan(
        pilot.DEFAULT_MODELS, pilot.DEFAULT_EFFORTS, ("A", "B"), [*pilot.PILOT_TASKS], 1
    )
    assert len(plan) == 80 and len({p.key() for p in plan}) == 80


# --- estimate -----------------------------------------------------------------


def test_simulate_tokens_grows_context_and_respects_caps() -> None:
    caps = AgentCaps(
        max_model_requests=3, max_repairs=1, max_output_tokens=100, max_total_tokens=None
    )
    usage = pilot.simulate_tokens(1000, 100, 5, caps)
    t = pilot.TOOL_RETURN_TOKENS
    assert usage.output_tokens == 300
    assert usage.input_tokens == 1000 + (1100 + t) + (1200 + 2 * t)
    capped = AgentCaps(
        max_model_requests=3, max_repairs=1, max_output_tokens=100, max_total_tokens=1500
    )
    assert pilot.simulate_tokens(1000, 100, 5, capped).output_tokens == 200


def test_estimate_typical_and_worst() -> None:
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A"], ["MAT-E01"], 1)
    est = pilot.estimate_plan(plan, _chars, CAPS, PRICES)
    # worst: 1333 input x $1 + 1000 output (the cap) x $5, per million
    assert est.worst_usd == Decimal("0.006333")
    # typical: 1000 input + min(4000 typical, 1000 cap) output
    assert est.typical_usd == Decimal("0.006")
    assert est.unpriced_models == []


def test_worst_case_b_uses_every_request() -> None:
    a, b = (
        pilot.estimate_plan(
            pilot.make_plan(["p:cheap"], ["low"], [v], ["MAT-E01"], 1), _chars, CAPS, PRICES
        )
        for v in ("A", "B")
    )
    assert b.worst_usd > 4 * a.worst_usd  # 4 requests, growing context


def test_unpriced_model_reported() -> None:
    plan = pilot.make_plan(["p:unknown"], ["low"], ["A"], ["MAT-E01"], 1)
    assert pilot.estimate_plan(plan, _chars, CAPS, PRICES).unpriced_models == ["p:unknown"]


def test_max_usd_stops_before_running(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runner = FakeRunner()
    assert _main(tmp_path, "--max-usd", "0.01", runner=runner) == 3
    assert runner.calls == [] and not (tmp_path / "runs.jsonl").exists()
    captured = capsys.readouterr()
    assert "worst case" in captured.out and "over --max-worst-usd" in captured.err


def test_max_worst_usd_accepts_worst_case_but_spend_stop_holds(tmp_path: Path) -> None:
    runner = FakeRunner()  # each fake run costs $0.01
    code = _main(tmp_path, "--max-usd", "0.02", "--max-worst-usd", "1", runner=runner)
    assert code == 0 and len(runner.calls) == 2  # stopped by recorded spend


def test_spend_bound_is_max_usd_plus_one_run() -> None:
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A", "B"], ["MAT-E01", "MOT-E03"], 1)
    est = pilot.estimate_plan(plan, _chars, CAPS, PRICES)
    assert est.max_run_worst_usd > 0
    assert est.spend_bound(Decimal("0.001")) == Decimal("0.001") + est.max_run_worst_usd
    assert est.spend_bound(Decimal(100)) == est.worst_usd


def test_unpriced_model_stops(tmp_path: Path) -> None:
    runner = FakeRunner()
    argv = ["--models", "p:unknown", "--tasks", "MAT-E01", "--out-dir", str(tmp_path)]
    assert pilot.main(argv, runner=runner, chars=_chars, prices=PRICES, caps=CAPS) == 3
    assert runner.calls == []


def test_dry_run_runs_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runner, grader = FakeRunner(), FakeGrader()
    assert _main(tmp_path, "--dry-run", runner=runner, grader=grader) == 0
    assert runner.calls == [] and grader.calls == []
    out = capsys.readouterr().out
    assert "8 runs" in out or "= 4 runs" in out
    assert "typical" in out and "worst case" in out and "Dry run" in out


# --- running, resuming, retrying -----------------------------------------------


def test_runs_grades_and_resumes(tmp_path: Path) -> None:
    runner, grader = FakeRunner(), FakeGrader()
    assert _main(tmp_path, runner=runner, grader=grader) == 0
    assert len(runner.calls) == 4 and len(grader.calls) == 4
    assert (tmp_path / "summary.md").is_file()
    runner2, grader2 = FakeRunner(), FakeGrader()
    assert _main(tmp_path, runner=runner2, grader=grader2) == 0
    assert runner2.calls == [] and grader2.calls == []
    assert len(pilot.read_runs(tmp_path / "runs.jsonl")) == 4
    assert len(pilot.read_grades(tmp_path / "grades.jsonl")) == 4


def test_parallel_grading_resumes(tmp_path: Path) -> None:
    import threading

    records = [fake_record(task=t) for t in ("MAT-E01", "MOT-E03", "MAT-E02", "MOT-E01")]
    grades_path = tmp_path / "grades.jsonl"
    seen_threads: set[int] = set()
    barrier = threading.Barrier(2, timeout=5)

    def grader(record: RunRecord) -> GradeRecord:
        seen_threads.add(threading.get_ident())
        if record.task_id == "MAT-E02":
            raise RuntimeError("bridge down")
        if record.task_id in ("MAT-E01", "MOT-E03"):
            barrier.wait()  # proves two programs are graded at the same time
        return fake_grade(record, [(True, False)])

    with pytest.raises(RuntimeError, match="bridge down"):
        pilot.grade_all(records, grades_path, grader, log=lambda s: None, jobs=2)
    assert len(seen_threads) == 2
    assert {g.task_id for g in pilot.read_grades(grades_path)} == {"MAT-E01", "MOT-E03", "MOT-E01"}

    calls: list[str] = []

    def grader2(record: RunRecord) -> GradeRecord:
        calls.append(record.task_id)
        return fake_grade(record, [(True, False)])

    grades = pilot.grade_all(records, grades_path, grader2, log=lambda s: None, jobs=2)
    assert calls == ["MAT-E02"] and len(grades) == 4
    assert len(pilot.read_grades(grades_path)) == 4


def test_model_error_retried_once_only(tmp_path: Path) -> None:
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A"], ["MAT-E01"], 1)
    runs = tmp_path / "runs.jsonl"
    runner = FakeRunner(["model_error", "model_error", "model_error"])
    pilot.run_plan(plan, runs, runner, Decimal(100), log=lambda s: None)
    assert len(runner.calls) == 2  # first try and one retry
    pilot.run_plan(plan, runs, runner, Decimal(100), log=lambda s: None)
    assert len(runner.calls) == 2  # never a third attempt, even after a restart


def test_model_error_then_ok_on_restart(tmp_path: Path) -> None:
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A"], ["MAT-E01"], 1)
    runs = tmp_path / "runs.jsonl"
    pilot.append_jsonl(runs, fake_record(status="model_error", program=None).model_dump_json())
    runner = FakeRunner(["ok"])
    records = pilot.run_plan(plan, runs, runner, Decimal(100), log=lambda s: None)
    assert len(runner.calls) == 1
    (chosen,) = pilot.chosen_records(plan, records)
    assert chosen.status == "ok"


def test_quota_error_stops_the_sweep_and_is_rerun_later(tmp_path: Path) -> None:
    """22 Dec: credit ran out in seed 2, and 298 runs were recorded as model errors."""
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A"], ["MAT-E01", "MOT-E03", "MAT-E02"], 1)
    runs = tmp_path / "runs.jsonl"
    runner = FakeRunner(["ok", "quota"])
    with pytest.raises(pilot.QuotaExhausted):
        pilot.run_plan(plan, runs, runner, Decimal(100), log=lambda s: None)
    assert len(runner.calls) == 2  # stopped at the first quota error, no retry
    runner = FakeRunner()
    records = pilot.run_plan(plan, runs, runner, Decimal(100), log=lambda s: None)
    assert [r.task_id for r in runner.calls] == ["MOT-E03", "MAT-E02"]  # rerun, then on
    assert [r.status for r in pilot.chosen_records(plan, records)] == ["ok"] * 3


def test_quota_errors_from_an_old_sweep_do_not_use_up_attempts(tmp_path: Path) -> None:
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A"], ["MAT-E01"], 1)
    runs = tmp_path / "runs.jsonl"
    old = fake_record(status="model_error", program=None)
    old = old.model_copy(update={"error": "ModelQuotaExceededError (HTTP 429)"})
    pilot.append_jsonl(runs, old.model_dump_json())
    pilot.append_jsonl(runs, old.model_copy(update={"run_id": "b" * 32}).model_dump_json())
    runner = FakeRunner(["ok"])
    pilot.run_plan(plan, runs, runner, Decimal(100), log=lambda s: None)
    assert len(runner.calls) == 1


def _quota(record: RunRecord) -> RunRecord:
    return record.model_copy(
        update={"status": "model_error", "error": "ModelQuotaExceededError (HTTP 429)"}
    )


def test_quota_error_text_matches_what_run_agent_records() -> None:
    """Guards against a pydantic_ai rename silently turning the quota stop off."""
    from pydantic_ai.exceptions import ModelHTTPError, ModelQuotaExceededError

    from agent.core import _error_text  # pyright: ignore[reportPrivateUsage]

    exc = ModelHTTPError.for_category(ModelQuotaExceededError, status_code=429, model_name="m")
    record = fake_record(status="model_error", program=None)
    assert pilot.is_quota_error(record.model_copy(update={"error": _error_text(exc)}))


def test_quota_mixed_with_ordinary_model_errors() -> None:
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A"], ["MAT-E01"], 1)
    (run,) = plan
    error = fake_record(status="model_error", program=None)
    quota = _quota(fake_record(program=None))
    assert pilot.attempts_left(run, [error, quota]) == 1
    assert pilot.chosen_records(plan, [error, quota]) == [error]
    assert pilot.attempts_left(run, [error, quota, error]) == 0
    assert pilot.attempts_left(run, [quota, quota]) == 2
    assert pilot.chosen_records(plan, [quota, quota]) == []  # never really ran


def test_quota_on_the_retry_also_stops(tmp_path: Path) -> None:
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A"], ["MAT-E01", "MOT-E03"], 1)
    runner = FakeRunner(["model_error", "quota"])
    with pytest.raises(pilot.QuotaExhausted):
        pilot.run_plan(plan, tmp_path / "runs.jsonl", runner, Decimal(100), log=lambda s: None)
    assert len(runner.calls) == 2


def test_spend_stop_does_not_grade_a_quota_only_run(tmp_path: Path) -> None:
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A"], ["MAT-E01", "MOT-E03"], 1)
    runs = tmp_path / "runs.jsonl"
    pilot.append_jsonl(runs, fake_record(cost="9").model_dump_json())
    pilot.append_jsonl(runs, _quota(fake_record(task="MOT-E03", program=None)).model_dump_json())
    records = pilot.run_plan(plan, runs, FakeRunner(), Decimal(8), log=lambda s: None)
    assert [r.task_id for r in pilot.chosen_records(plan, records)] == ["MAT-E01"]


def test_main_stops_on_quota_without_grading(tmp_path: Path) -> None:
    grader = FakeGrader()
    assert _main(tmp_path, runner=FakeRunner(["ok", "quota"]), grader=grader) == 4
    assert grader.calls == []
    assert not (tmp_path / "grades.jsonl").exists() and not (tmp_path / "summary.md").exists()
    assert _main(tmp_path, grader=grader) == 0  # resumes once credit is back
    assert (tmp_path / "summary.md").exists()


def test_other_failures_are_not_retried(tmp_path: Path) -> None:
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A"], ["MAT-E01"], 1)
    runner = FakeRunner(["output_error"])
    pilot.run_plan(plan, tmp_path / "runs.jsonl", runner, Decimal(100), log=lambda s: None)
    assert len(runner.calls) == 1


def test_recorded_spend_stops_the_run(tmp_path: Path) -> None:
    plan = pilot.make_plan(["p:cheap"], ["low"], ["A"], ["MAT-E01", "MOT-E03", "MAT-E02"], 1)
    runner = FakeRunner()  # each fake run costs $0.01
    pilot.run_plan(plan, tmp_path / "runs.jsonl", runner, Decimal("0.02"), log=lambda s: None)
    assert len(runner.calls) == 2


def test_end_to_end_with_test_model(fake_plcworld: Path, tmp_path: Path) -> None:
    """The real run_agent with TestModel, under the pilot's loop."""
    prices = {"test:cheap": ModelPrice(Decimal("1"), Decimal("1"))}

    def runner(run: pilot.PlannedRun) -> tuple[RunRecord, list[Any]]:
        record, messages = run_agent(
            run.variant,
            run.task_id,
            TestModel(custom_output_args={"program": GOOD}, call_tools=[]),
            seed=run.seed,
            effort=run.effort,
            caps=CAPS,
            plcworld_dir=fake_plcworld,
            prices={"test:test": prices["test:cheap"]},
        )
        return record.model_copy(update={"model": run.model}), messages

    argv = ["--models", "test:cheap", "--efforts", "medium", "--tasks", "MAT-E01"]
    code = pilot.main(
        [*argv, "--out-dir", str(tmp_path)],
        runner=runner,
        grader=FakeGrader(),
        chars=_chars,
        n_conditions=lambda t: 3,
        prices=prices,
        caps=CAPS,
    )
    assert code == 0
    records = pilot.read_runs(tmp_path / "runs.jsonl")
    assert {r.variant for r in records} == {"A", "B"}
    assert all(r.effort == "medium" and r.cost_usd is not None for r in records)
    assert all(any("not sent" in w for w in r.settings_warnings) for r in records)
    summary = (tmp_path / "summary.md").read_text()
    assert "test:cheap" in summary and "Projected cost" in summary


# --- summary maths -------------------------------------------------------------


def test_summary_maths() -> None:
    refused = CheckCall(program_sha256="x", ran=False, is_repair=True)
    ran = CheckCall(program_sha256="x", ran=True, is_repair=False, ok=False, n_issues=1)
    a1 = fake_record(tokens=(1000, 200), cost="0.010", duration=2.0, reasoning=50)
    a2 = fake_record(tokens=(3000, 600), cost="0.030", duration=4.0, task="MOT-E03", reasoning=150)
    a3 = fake_record(
        status="output_error", program=None, tokens=(1000, 100), cost="0.020", duration=3.0
    )
    b1 = fake_record(variant="B", status="cap_exceeded", checks=[ran, ran, refused], cost="0.05")
    b2 = fake_record(variant="B", checks=[ran], cost="0.07", task="MOT-E03")
    grades = [
        fake_grade(a1, [(True, False), (True, False), (True, False)]),  # all pass
        fake_grade(a2, [(True, True), (False, False), (None, None)]),  # infra error
        fake_grade(a3, []),  # no program: fails all 3 conditions
        fake_grade(b1, [(True, False), (False, None), (True, False)]),
        fake_grade(b2, [(True, False), (True, False), (True, False)]),
    ]
    summaries = pilot.summarize([a1, a2, a3, b1, b2], grades, {"MAT-E01": 3, "MOT-E03": 3})
    a, b = summaries
    assert (a.variant, b.variant) == ("A", "B")
    assert a.runs == 3 and a.statuses == {"ok": 2, "output_error": 1}
    assert a.mean_in == pytest.approx(5000 / 3) and a.max_in == 3000
    assert a.mean_out == pytest.approx(300) and a.max_out == 600
    assert a.mean_reasoning == pytest.approx(200 / 3)
    assert a.mean_cost_usd == pytest.approx(0.02)
    assert a.mean_seconds == pytest.approx(3.0)
    # conditions: a1 3/3, a2 1/2 scored (1 infra), a3 0/3 -> 4/8
    assert a.condition_success == pytest.approx(4 / 8) and a.conditions_scored == 8
    assert a.infra_errors == 1
    # task success: a1 pass, a3 fail, a2 left out (infra) -> 1/2
    assert a.task_success == pytest.approx(0.5) and a.runs_scored == 2
    # safety: a1 0/3, a2 1/2 (one V unknown) -> 1/5
    assert a.safety_violation_rate == pytest.approx(1 / 5)
    assert a.mean_checks is None and a.request_cap_hits is None
    assert b.condition_success == pytest.approx(5 / 6) and b.task_success == pytest.approx(0.5)
    assert b.safety_violation_rate == 0
    assert b.mean_checks == pytest.approx(2.0)
    assert b.request_cap_hits == 1 and b.repair_cap_hits == 1

    assert a.mean_final_checks is None and a.final_passed is None
    assert b.mean_final_checks == 0 and b.final_passed == 0

    projected = pilot.project_full_plan(summaries)
    expected = 2000 * (0.02 + 0.06 + 0.06 * 1.2) / 3
    assert projected[("p:cheap", "low")] == pytest.approx(expected)
    text = pilot.render_summary(summaries, CAPS)
    assert "| p:cheap | low | A | 3 |" in text and f"{expected:.2f}" in text


def test_final_check_summary() -> None:
    b1 = fake_record(variant="B").model_copy(
        update={"final_check_calls": 2, "final_check_failures": 1, "final_repair_turns": 1,
                "final_check_passed": True}
    )  # fmt: skip
    b2 = fake_record(variant="B").model_copy(
        update={"final_check_calls": 3, "final_check_failures": 3, "final_repair_turns": 2,
                "final_check_passed": False}
    )  # fmt: skip
    a = fake_record()
    summaries = pilot.summarize([a, b1, b2], [], {})
    sb = next(s for s in summaries if s.variant == "B")
    assert sb.mean_final_checks == pytest.approx(2.5) and sb.runs_final_check_failed == 2
    assert sb.mean_final_repair_turns == pytest.approx(1.5) and sb.final_passed == 1
    text = pilot.render_summary(summaries, CAPS, "Pilot summary (hard)")
    assert "# Pilot summary (hard)" in text and "## Final check" in text
    assert "| p:cheap | low | B | 2 | 0.00 | 2.50 | 2 | 1.50 | 1/2 (50%) |" in text


def test_old_run_records_still_load() -> None:
    data = fake_record().model_dump()
    for key in ("final_check_calls", "final_check_failures", "final_repair_turns",
                "final_check_passed"):  # fmt: skip
        data.pop(key)
    data["schema_version"] = "agent-run/2"
    old = RunRecord.model_validate(data)
    assert old.final_check_calls == 0 and old.final_check_passed is None


def test_projection_needs_both_variants() -> None:
    s = pilot.summarize([fake_record()], [], {})
    assert pilot.project_full_plan(s) == {("p:cheap", "low"): None}


def test_cost_usd_matches_token_usage() -> None:
    from agent.config import cost_usd

    usage = TokenUsage(input_tokens=2_000_000, output_tokens=1_000_000)
    assert cost_usd("p:cheap", usage, True, PRICES) == Decimal("7")


# --- variant C -------------------------------------------------------------------


def test_default_variants_are_a_and_b(tmp_path: Path) -> None:
    args = pilot.parse_args(["--out-dir", str(tmp_path)])
    assert args.variants == ["A", "B"]


def test_variant_c_allowed_and_unavailable_tasks_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from sim.ranges import UNRESOLVED

    # No real dev task is unresolved since 21 Dec; mark one to test the message.
    monkeypatch.setitem(UNRESOLVED, "MAT-M15", ["stimulus"])
    argv = ["--models", "p:cheap", "--efforts", "low", "--variants", "C"]
    argv += ["--tasks", "MAT-E01", "MAT-M15", "--out-dir", str(tmp_path), "--dry-run"]
    code = pilot.main(argv, chars=_chars, prices=PRICES, caps=CAPS)
    assert code == 0
    out = capsys.readouterr().out
    assert "C has no simulation on" in out and "MAT-M15" in out.split("C has no simulation")[1]
    assert "MAT-E01" not in out.split("C has no simulation on")[1].splitlines()[0]


def test_c_summary_has_simulate_table() -> None:
    record = fake_record(variant="C").model_copy(
        update={"simulate_calls": 2, "simulate_rejected": 1, "simulation_available": True,
                "tested_conditions_match": False}
    )  # fmt: skip
    (s,) = pilot.summarize([record], [], {"MAT-E01": 3})
    assert s.mean_simulate_calls == 2 and s.mean_simulate_rejected == 1
    assert s.runs_tested_conditions_mismatch == 1 and s.runs_simulation_unavailable == 0
    assert s.runs_listing_unrun == 0
    assert "## Simulate (C)" in pilot.render_summary([s], CAPS)


def test_dev_preset_uses_the_shared_caps_on_all_dev_tasks() -> None:
    from agent.config import DEFAULT_CAPS
    from agent.repo import read_split

    dev = pilot.PRESETS["dev"]
    assert dev.caps == DEFAULT_CAPS
    assert set(dev.tasks) == set(read_split()["dev"]) and len(dev.tasks) == 40
    assert pilot.check_dev_tasks(dev.tasks) == list(dev.tasks)


def test_shared_caps_decided_12_dec() -> None:
    from agent.config import DEFAULT_CAPS

    assert (
        DEFAULT_CAPS.max_model_requests,
        DEFAULT_CAPS.max_repairs,
        DEFAULT_CAPS.max_output_tokens,
        DEFAULT_CAPS.max_total_tokens,
        DEFAULT_CAPS.max_simulate_calls,
    ) == (6, 2, 32768, 120_000, 4)
