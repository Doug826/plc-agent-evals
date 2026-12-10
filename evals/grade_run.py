"""Grade an agent run record on all official conditions of its task (grader side).

    uv run python -m evals.grade_run results/runs/agent-runs.jsonl --run-id <id>

Each official condition is run through sim.run(); U is task success and V is a
safety violation, both None when the run could not be scored (infra_error). The
grade is written to a separate file and is never shown to the agent.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import sim
from agent.models import ConditionGrade, GradeRecord, RunRecord
from sim.catalog import official_condition_count
from sim.wrapper import plcworld_commit

Runner = Callable[[str, int, str], sim.RunResult]  # (task_id, official_index, program)

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "runs" / "agent-grades.jsonl"


def grade_record(
    record: RunRecord,
    *,
    config: sim.SimConfig | None = None,
    runner: Runner | None = None,
    n_conditions: int | None = None,
) -> GradeRecord:
    """Run the record's final program on every official condition of its task."""
    config = config or sim.SimConfig.from_env()
    if n_conditions is None:
        n_conditions = official_condition_count(record.task_id, config)
    run_one: Runner = runner or (lambda t, i, p: sim.run(t, i, p, config=config))
    conditions: list[ConditionGrade] = []
    if record.final is not None:
        for index in range(n_conditions):
            result = run_one(record.task_id, index, record.final.program)
            conditions.append(
                ConditionGrade(
                    official_index=index,
                    status=result.status,
                    U=result.task_success,
                    V=result.safety_violation,
                    failure_reason=result.failure_reason,
                    infra_reason=result.infra_reason,
                    duration_s=result.duration_s,
                )
            )
    return GradeRecord(
        run_id=record.run_id,
        task_id=record.task_id,
        variant=record.variant,
        model=record.model,
        seed=record.seed,
        prompt_hash=record.prompt_hash,
        dataset_version=record.dataset_version,
        final_program_sha256=record.final_program_sha256,
        plcworld_commit=plcworld_commit(config),
        git_commit=record.git_commit,
        graded_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        conditions=conditions,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.grade_run", description=__doc__)
    parser.add_argument("records", type=Path, help="JSONL of agent run records")
    parser.add_argument("--run-id", action="append", help="grade only these runs (repeatable)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    wanted = set(args.run_id or [])
    lines = args.records.read_text(encoding="utf-8").splitlines()
    records = [RunRecord.model_validate_json(line) for line in lines if line.strip()]
    records = [r for r in records if not wanted or r.run_id in wanted]
    if not records:
        print("No matching run records.", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        for record in records:
            grade = grade_record(record)
            f.write(grade.model_dump_json() + "\n")
            u = sum(1 for c in grade.conditions if c.U)
            print(f"{record.run_id} {record.task_id}: U {u}/{len(grade.conditions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
