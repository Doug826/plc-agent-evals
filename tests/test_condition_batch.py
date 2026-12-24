from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from outdir_fixtures import fake_run, write_outdir

from agent.models import SimulateCall
from evals import condition_batch
from sim import guard
from sim.config import SimConfig

_DIR = os.environ.get("PLCWORLD_DIR")
PLCWORLD = Path(_DIR).resolve() if _DIR else None
needs_plcworld = pytest.mark.skipif(
    PLCWORLD is None or not (PLCWORLD / "evaluator").is_dir(), reason="needs PLCWORLD_DIR"
)
GRIP = "parameters/parent_parameters/grip_seconds"


def _sim(
    values: dict[str, Any], outcome: Any = "ran", agent: str | None = "passed"
) -> SimulateCall:
    return SimulateCall(
        program_sha256="abc", values=values, outcome=outcome,
        counted=outcome in ("ran", "rejected"), agent_outcome=agent,
    )  # fmt: skip


@pytest.mark.integration
@needs_plcworld
def test_batch_takes_ran_calls_merges_duplicates_and_marks_officials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert PLCWORLD is not None
    monkeypatch.setenv("PLCWORLD_DIR", str(PLCWORLD))
    config = SimConfig.from_env()
    officials = guard._official_scenarios(config.plcworld_dir, "MAT-E01")  # pyright: ignore[reportPrivateUsage]
    # Official 0 has Start at scan 3, the value C's conditions are kept at, so a
    # condition with its grip time is that official exactly.
    official_grip = officials[0]["parameters"]["parent_parameters"]["grip_seconds"]
    same = {GRIP: official_grip}
    sims = [_sim({GRIP: 0.11}), _sim({GRIP: 0.11}, agent="failed"), _sim({GRIP: 9}, "rejected")]
    d = write_outdir(
        tmp_path / "s1",
        [
            (fake_run("C", "MAT-E01", 1, sims=sims), [(True, False, None)]),
            (fake_run("C", "MAT-E01", 2, sims=[_sim(same)]), [(True, False, None)]),
            (fake_run("B", "MAT-E01", 1, sims=[_sim({GRIP: 0.12})]), [(True, False, None)]),
        ],
    )  # fmt: skip
    out = tmp_path / "batch.json"
    assert condition_batch.main([str(d), "--out", str(out)]) == 0
    batch = json.loads(out.read_text())
    assert batch["counts"]["calls_that_ran"] == 3  # C only, ran only
    entries = batch["tasks"]["MAT-E01"]
    assert [e["values"][GRIP] for e in entries] == [0.11, official_grip]
    assert entries[0]["c_program_outcome"] == ["passed", "failed"] and len(entries[0]["runs"]) == 2
    assert entries[0]["scenario"]["id"] == "MAT-E01-C001"
    assert entries[0]["matches_official"] is None
    assert entries[1]["matches_official"] == str(officials[0]["id"])
    assert batch["counts"]["could_not_rebuild"] == 0
