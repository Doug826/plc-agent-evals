"""One CSV row per failed official condition, for hand-labelling a failure taxonomy.

    uv run python -m evals.failure_sheet cvb-20/seed-1 cvb-20/seed-2 --out failures.csv

A failed condition is one the grader scored U false, or with a safety violation.
Records are chosen as in evals.paired_table (retries are superseded). A run with no final
program, or with a program but no graded conditions, gets one row with an empty condition
id. Infrastructure failures (model_error, check_unavailable) get no row and ungraded runs
are skipped; both counts are printed. The `label` and `notes` columns are left empty.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

from agent.models import RunRecord
from agent.pilot import read_grades, read_runs
from evals.paired_table import is_infra, select_records

COLUMNS = [
    "task", "tier", "family", "variant", "model", "seed", "run_id", "condition",
    "failure_reason", "safety", "check_errors", "simulate_calls", "simulate_history",
    "final_program_sha256", "label", "notes",
]  # fmt: skip


def task_parts(task_id: str) -> tuple[str, str]:
    """(tier, family) from an id like MAT-E01."""
    family, _, rest = task_id.partition("-")
    return rest[:1], family


def check_errors(record: RunRecord) -> int:
    return sum(1 for c in record.checks if c.ran and c.ok is False)


def simulate_history(record: RunRecord) -> str:
    return "; ".join(
        f"{s.outcome}/{s.agent_outcome}" if s.agent_outcome else s.outcome
        for s in record.simulate_log
    )


def rows_for(out_dirs: Sequence[Path]) -> tuple[list[dict[str, str]], int, int]:
    """(rows, infra-failed runs left out, ungraded runs skipped)."""
    runs: list[RunRecord] = []
    grades = {}
    for d in out_dirs:
        runs.extend(read_runs(d / "runs.jsonl"))
        grades.update({g.run_id: g for g in read_grades(d / "grades.jsonl")})
    rows: list[dict[str, str]] = []
    infra = ungraded = 0
    for r in select_records(runs):
        if is_infra(r):
            infra += 1
            continue
        grade = grades.get(r.run_id)
        if grade is None or (r.final is not None and not grade.conditions):
            # The grader produced nothing: not a program failure, so no row (as paired_table).
            ungraded += 1
            continue
        tier, family = task_parts(r.task_id)
        base = {
            "task": r.task_id,
            "tier": tier,
            "family": family,
            "variant": r.variant,
            "model": r.model,
            "seed": "" if r.seed is None else str(r.seed),
            "run_id": r.run_id,
            "check_errors": str(check_errors(r)),
            "simulate_calls": str(r.simulate_calls) if r.variant == "C" else "",  # counted calls
            "simulate_history": simulate_history(r) if r.variant == "C" else "",
            "final_program_sha256": r.final_program_sha256 or "",
            "label": "",
            "notes": "",
        }
        if r.final is None:
            reason = f"no final program ({r.status})"
            rows.append({**base, "condition": "", "failure_reason": reason, "safety": ""})
            continue
        for c in grade.conditions:
            if c.status != "ok" or not (c.U is False or c.V is True):
                continue
            rows.append(
                {
                    **base,
                    "condition": str(c.official_index),
                    "failure_reason": c.failure_reason or "",
                    "safety": "" if c.V is None else ("true" if c.V else "false"),
                }
            )
    return rows, infra, ungraded


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.failure_sheet", description=__doc__)
    parser.add_argument("out_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for d in args.out_dirs:
        if not (d / "runs.jsonl").is_file() or not (d / "grades.jsonl").is_file():
            print(f"{d}: runs.jsonl and grades.jsonl are both needed.", file=sys.stderr)
            return 1
    rows, infra, ungraded = rows_for(args.out_dirs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{infra} infrastructure-failed runs left out; {ungraded} ungraded runs skipped.")
    print(f"Wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
