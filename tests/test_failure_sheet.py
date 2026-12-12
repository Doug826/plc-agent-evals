from __future__ import annotations

import csv
from pathlib import Path

from outdir_fixtures import fake_run, fake_sim, write_outdir

from agent.models import CheckCall
from evals import failure_sheet


def test_failure_rows(tmp_path: Path) -> None:
    checks = [
        CheckCall(program_sha256="a", ran=True, is_repair=False, ok=False),
        CheckCall(program_sha256="a", ran=True, is_repair=True, ok=True),
    ]
    sims = [fake_sim("ran", "failed"), fake_sim("rejected")]
    d = write_outdir(
        tmp_path / "seed-1",
        [
            (fake_run("C", "MOT-H02", 3, checks=checks, sims=sims),
             [(True, False, None), (False, False, "timing"), (True, True, None),
              (None, None, None)]),
            (fake_run("B", "MAT-E01", 3), [(True, False, None)]),
            (fake_run("B", "MAT-M02", 3, status="cap_exceeded", has_final=False), []),
            (fake_run("B", "MAT-M03", 3), None),  # ungraded: no rows
        ],
    )  # fmt: skip
    out = tmp_path / "f.csv"
    assert failure_sheet.main([str(d), "--out", str(out)]) == 0
    rows = list(csv.DictReader(out.open(encoding="utf-8", newline="")))
    assert [r["task"] for r in rows] == ["MOT-H02", "MOT-H02", "MAT-M02"]
    first, second, third = rows
    assert (first["tier"], first["family"], first["variant"], first["seed"]) == (
        "H",
        "MOT",
        "C",
        "3",
    )
    assert (first["condition"], first["failure_reason"], first["safety"]) == (
        "1",
        "timing",
        "false",
    )
    assert (second["condition"], second["failure_reason"], second["safety"]) == ("2", "", "true")
    assert first["check_errors"] == "1"
    assert first["simulate_calls"] == "2"
    assert first["simulate_history"] == "ran/failed; rejected"
    assert first["final_program_sha256"] == "abc123"
    assert first["label"] == first["notes"] == ""
    assert third["condition"] == ""
    assert third["failure_reason"] == "no final program (cap_exceeded)"
    assert third["simulate_calls"] == ""  # not C


def test_missing_files(tmp_path: Path) -> None:
    assert failure_sheet.main([str(tmp_path), "--out", str(tmp_path / "x.csv")]) == 1
