from __future__ import annotations

from pathlib import Path

import pytest
from outdir_fixtures import fake_run, fake_sim, write_outdir

from agent.models import CheckCall
from evals import paired_table

P = (True, False, None)
F = (False, False, "late")


def _dir(tmp_path: Path) -> Path:
    items = [
        # T1: both at ceiling.
        (fake_run("B", "MAT-E01", 1, cost="0.10"), [P, P]),
        (fake_run("C", "MAT-E01", 1, cost="0.20"), [P, P]),
        # T2: C better.
        (fake_run("B", "MAT-M01", 1), [P, F]),
        (fake_run("C", "MAT-M01", 1, sims=[fake_sim("ran", "passed")]), [P, P]),
        # T3: C worse; C's own simulate passed but an official condition failed.
        (fake_run("B", "MOT-H01", 1), [P, P]),
        (
            fake_run("C", "MOT-H01", 1, sims=[fake_sim("ran", "passed"), fake_sim("rejected")]),
            [P, (False, True, "x")],
        ),
        # T4: equal, below ceiling; B has an infra error, C a cap hit and no final program.
        (
            fake_run(
                "B",
                "MOT-E01",
                1,
                checks=[CheckCall(program_sha256="a", ran=True, is_repair=False, ok=False)],
            ),
            [P, (None, None, None)],
        ),
        (fake_run("C", "MOT-E01", 1, status="cap_exceeded", has_final=False), []),
        # Unpaired: C missing for seed 2 of T1.
        (fake_run("B", "MAT-E01", 2), [P, P]),
    ]
    return write_outdir(tmp_path / "seed-1", items)  # type: ignore[arg-type]


def test_render_counts(tmp_path: Path) -> None:
    text = paired_table.render([_dir(tmp_path)], "B", "C")
    assert "| B | 5 (5 graded) | 8/9 (88.9%) | 3/4 | 0/9 (0.0%) | 1 | 0 | 0.10 | 10.00 |" in text
    # C: 2/2, 2/2, 1/2, and no final program -> 0 of 2 (most conditions seen for the task).
    assert "| C | 4 (4 graded) | 5/8 (62.5%) | 2/4 | 1/6 (16.7%) | 0 | 1 | 0.12 | 10.00 |" in text
    assert "| MAT-M01 | 1 | 1/2 | 2/2 |" in text
    assert "- paired runs: 4 over 4 tasks" in text
    assert "C higher: 1; equal: 1; lower: 2" in text
    assert "at ceiling" in text and "both variants): 1" in text
    assert "- B only: MAT-E01 seed 2" in text
    assert "mean simulate calls: 0.75" in text
    assert "mean rejected: 0.25" in text
    assert "failed an official condition: 1" in text
    assert text.rstrip().endswith(paired_table.FOOTER)


def test_seeds_across_dirs_pair_separately(tmp_path: Path) -> None:
    d1 = write_outdir(
        tmp_path / "seed-1",
        [(fake_run("B", "MAT-E01", 1), [P]), (fake_run("C", "MAT-E01", 1), [P])],
    )
    d2 = write_outdir(
        tmp_path / "seed-2",
        [(fake_run("B", "MAT-E01", 2), [F]), (fake_run("C", "MAT-E01", 2), [P])],
    )
    text = paired_table.render([d1, d2], "B", "C")
    assert "| MAT-E01 | 1 | 1/1 | 1/1 |" in text
    assert "| MAT-E01 | 2 | 0/1 | 1/1 |" in text
    assert "paired runs: 2 over 1 tasks" in text
    assert "C higher: 1; equal: 0; lower: 0" in text
    assert "- none" in text


def test_ungraded_pair_is_unpaired(tmp_path: Path) -> None:
    d = write_outdir(
        tmp_path / "s",
        [(fake_run("B", "MAT-E01", 1), [P]), (fake_run("C", "MAT-E01", 1), None)],
    )
    text = paired_table.render([d], "B", "C")
    assert "not graded for both: MAT-E01 seed 1" in text
    assert "paired runs: 0" in text


def test_cli_writes_file_and_checks_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _dir(tmp_path)
    out = tmp_path / "out" / "t.md"
    assert paired_table.main([str(d), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Paired table: B vs C")
    assert paired_table.main([str(tmp_path / "missing")]) == 1
    assert paired_table.main([str(d), "--a", "B", "--b", "B"]) == 2
