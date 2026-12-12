from __future__ import annotations

import csv
from pathlib import Path

import pytest
from outdir_fixtures import fake_run, fake_sim, write_outdir

from agent.models import CheckCall
from evals import failure_sheet


def test_failure_rows(tmp_path: Path) -> None:
    checks = [
        CheckCall(program_sha256="a", ran=True, is_repair=False, ok=False),
        CheckCall(program_sha256="a", ran=True, is_repair=True, ok=True),
    ]
    sims = [fake_sim("ran", "failed"), fake_sim("rejected"), fake_sim("could_not_run")]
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
    assert first["simulate_calls"] == "2"  # counted calls only, as the run record
    assert first["simulate_history"] == "ran/failed; rejected; could_not_run"
    assert first["final_program_sha256"] == "abc123"
    assert first["label"] == first["notes"] == ""
    assert third["condition"] == ""
    assert third["failure_reason"] == "no final program (cap_exceeded)"
    assert third["simulate_calls"] == ""  # not C


def test_missing_files(tmp_path: Path) -> None:
    assert failure_sheet.main([str(tmp_path), "--out", str(tmp_path / "x.csv")]) == 1


def test_infra_ungraded_and_no_conditions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = write_outdir(
        tmp_path / "s",
        [
            (fake_run("B", "MAT-E01", 1, status="model_error", has_final=False), []),
            (fake_run("B", "MAT-E02", 1, status="check_unavailable", has_final=False), []),
            (fake_run("B", "MAT-E03", 1), None),
            (fake_run("B", "MAT-E04", 1), []),  # program, nothing graded
            (fake_run("B", "MAT-E05", 1), [(False, None, "late")]),
            # a retry of a model_error that succeeded: one row only
            (fake_run("B", "MAT-E06", 1, status="model_error", has_final=False), []),
            (fake_run("B", "MAT-E06", 1), [(False, False, "x")]),
        ],
    )
    out = tmp_path / "f.csv"
    assert failure_sheet.main([str(d), "--out", str(out)]) == 0
    msg = capsys.readouterr().out
    # MAT-E04 has a program but nothing graded: skipped and counted, as in paired_table.
    assert "2 infrastructure-failed runs left out; 2 ungraded runs skipped." in msg
    rows = list(csv.DictReader(out.open(encoding="utf-8", newline="")))
    assert [r["task"] for r in rows] == ["MAT-E05", "MAT-E06"]
    assert rows[0]["safety"] == ""  # V unknown, not "false"
    assert rows[1]["safety"] == "false"
