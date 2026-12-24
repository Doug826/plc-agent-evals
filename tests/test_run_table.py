from __future__ import annotations

import csv
from pathlib import Path

from outdir_fixtures import Cond, fake_run, write_outdir

from agent.models import RunRecord
from evals import run_table


def test_one_row_per_chosen_run_with_its_plant_cluster(tmp_path: Path) -> None:
    ok: Cond = (True, False, None)
    bad: Cond = (False, True, "x")
    items: list[tuple[RunRecord, list[Cond] | None]] = [
        (fake_run("B", "MAT-E01", 1), [ok, bad, ok]),
        (fake_run("C", "MAT-E01", 1), [ok, ok, ok]),
        (fake_run("C", "MAT-M12", 1, status="cap_exceeded", has_final=False), []),
        (fake_run("B", "MAT-M12", 1, status="model_error", has_final=False), []),
        (fake_run("B", "MAT-E02", 1), None),  # ungraded
    ]
    d = write_outdir(tmp_path / "seed-1", items)
    out = tmp_path / "runs.csv"
    assert run_table.main([str(d), "--out", str(out)]) == 0
    rows = list(csv.DictReader(out.open(encoding="utf-8", newline="")))
    got = [(r["task"], r["variant"], r["conditions_passed"], r["conditions_scored"],
            r["task_passed"], r["safety_violations"]) for r in rows]  # fmt: skip
    # MAT-M12's no-program run is skipped: its condition count comes from graded runs of
    # the task, and there are none here. Infra and ungraded runs get no row.
    assert got == [("MAT-E01", "B", "2", "3", "0", "1"), ("MAT-E01", "C", "3", "3", "1", "0")]
    # MAT-E01 and MAT-M12 share a plant, so they share a cluster.
    clusters = run_table.task_clusters()
    assert rows[0]["plant_cluster"] == clusters["MAT-E01"] == clusters["MAT-M12"]
    assert rows[0]["tier"] == "E" and rows[0]["family"] == "MAT"


def test_columns_cover_every_task_in_the_cluster_file() -> None:
    import json

    split = json.loads((run_table.CLUSTERS.parent / "split-v2.json").read_text())
    clusters = run_table.task_clusters()
    for name in ("dev", "test"):
        assert set(split[name]) <= set(clusters), name
