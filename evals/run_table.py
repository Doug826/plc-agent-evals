"""One CSV row per chosen run, the input for the paired, cluster-resampled bootstrap.

    uv run python -m evals.run_table bvc-v5/seed-1 bvc-v5/seed-2 bvc-v5/seed-3 --out runs.csv

Records are chosen as in evals.paired_table (retries are superseded). Infrastructure
failures and ungraded runs get no row (the counts are printed); a run with no program
counts every condition of its task as failed. `plant_cluster` is the task's cluster in
tasks/plant-clusters-v2.json: tasks that share a plant share a cluster, and the
bootstrap resamples clusters, not tasks (docs/split-v2-rule.md).

This file only arranges the data. The bootstrap itself is Doug's (CLAUDE.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from evals.paired_table import all_passed, conditions_per_task, load, select_records, view

CLUSTERS = Path(__file__).resolve().parent.parent / "tasks" / "plant-clusters-v2.json"
COLUMNS = [
    "task", "plant_cluster", "tier", "family", "seed", "variant", "model", "effort",
    "prompt_version", "conditions_passed", "conditions_scored", "task_passed",
    "safety_violations", "safety_scored", "cost_usd", "duration_s", "run_id",
]  # fmt: skip


def task_clusters(path: Path = CLUSTERS) -> dict[str, str]:
    return dict(json.loads(path.read_text(encoding="utf-8"))["task_cluster"])


def rows(out_dirs: Sequence[Path]) -> tuple[list[dict[str, object]], dict[str, int]]:
    loaded = load(out_dirs)
    chosen = select_records(loaded.runs)
    n_task = conditions_per_task(chosen, loaded.grades)
    clusters = task_clusters()
    out: list[dict[str, object]] = []
    skipped = {"infra": 0, "ungraded": 0, "unknown_condition_count": 0}
    for record in chosen:
        v = view(record, loaded.grades, n_task)
        if v.kind in ("infra", "ungraded"):
            skipped[v.kind] += 1
            continue
        if v.kind == "no_program":
            if v.conditions is None:
                skipped["unknown_condition_count"] += 1
                continue
            passed, scored = 0, v.conditions
        else:
            passed, scored = v.passed, v.scored
        family, _, rest = record.task_id.partition("-")
        out.append(
            {
                "task": record.task_id,
                "plant_cluster": clusters[record.task_id],
                "tier": rest[:1],
                "family": family,
                "seed": record.seed,
                "variant": record.variant,
                "model": record.model,
                "effort": record.effort,
                "prompt_version": record.prompt_version,
                "conditions_passed": passed,
                "conditions_scored": scored,
                "task_passed": int(all_passed(v)),
                "safety_violations": v.safety_violations,
                "safety_scored": v.safety_scored,
                "cost_usd": record.cost_usd if record.cost_usd is not None else "",
                "duration_s": round(record.duration_s, 1),
                "run_id": record.run_id,
            }
        )
    return out, skipped


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out_dirs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    table, skipped = rows(args.out_dirs)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(table)
    print(f"Wrote {len(table)} rows to {args.out}; skipped {skipped}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
