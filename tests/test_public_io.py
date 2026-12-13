"""Tests for the public I/O table reader and the completion-flag rule (agent/public_inputs.py)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from test_agent import PLCWORLD, needs_plcworld

from agent.public_inputs import (
    PublicInputError,
    PublicSignal,
    completion_flag,
    load_public_io,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _add_spec(root: Path, io: list[dict[str, str]]) -> None:
    """Give the fake MAT-E01 a public_spec.json and re-seal the fake inputs."""
    inputs = root / "inputs"
    rel = "tasks/material/easy/MAT-E01/public_spec.json"
    data = json.dumps({"task_id": "MAT-E01", "io": io}).encode()
    (inputs / rel).write_bytes(data)
    manifest = json.loads((inputs / "manifest.json").read_text())
    manifest["tasks"]["MAT-E01"].update(public_spec=rel, public_spec_sha256=_sha(data))
    manifest_bytes = json.dumps(manifest).encode()
    (inputs / "manifest.json").write_bytes(manifest_bytes)
    seal = json.loads((inputs / "input-seal.json").read_text())
    seal["manifest.json"] = _sha(manifest_bytes)
    (inputs / "input-seal.json").write_text(json.dumps(seal))


def _set_prompt(root: Path, text: str) -> None:
    inputs = root / "inputs"
    manifest = json.loads((inputs / "manifest.json").read_text())
    entry = manifest["tasks"]["MAT-E01"]
    (inputs / entry["input"]).write_text(text)
    entry["input_sha256"] = _sha(text.encode())
    manifest_bytes = json.dumps(manifest).encode()
    (inputs / "manifest.json").write_bytes(manifest_bytes)
    seal = json.loads((inputs / "input-seal.json").read_text())
    seal["manifest.json"] = _sha(manifest_bytes)
    (inputs / "input-seal.json").write_text(json.dumps(seal))


IO = [
    {"address": "X10", "direction": "input", "type": "BOOL", "meaning": "Start."},
    {"address": "Y2", "direction": "output", "type": "BOOL", "meaning": "Completion claim."},
]
TABLE = "| Address | Type | Direction | Meaning |\n|---|---|---|---|\n"
TABLE += "| X10 | BOOL | input | Start. |\n| Y2 | BOOL | output | Completion claim. |\n"


def test_reads_rows_in_order(fake_plcworld: Path) -> None:
    _add_spec(fake_plcworld, IO)
    _set_prompt(fake_plcworld, "# MAT-E01\n\n" + TABLE)
    signals = load_public_io("MAT-E01", fake_plcworld)
    assert [s.address for s in signals] == ["X10", "Y2"]
    assert signals[1] == PublicSignal("Y2", "output", "BOOL", "Completion claim.")


def test_row_missing_from_the_prompt_is_refused(fake_plcworld: Path) -> None:
    _add_spec(fake_plcworld, [*IO, {"address": "D99", "direction": "input", "type": "INT"}])
    _set_prompt(fake_plcworld, "# MAT-E01\n\n" + TABLE)
    with pytest.raises(PublicInputError, match="D99"):
        load_public_io("MAT-E01", fake_plcworld)


def test_tampered_spec_is_refused(fake_plcworld: Path) -> None:
    _add_spec(fake_plcworld, IO)
    _set_prompt(fake_plcworld, "# MAT-E01\n\n" + TABLE)
    path = fake_plcworld / "inputs" / "tasks" / "material" / "easy" / "MAT-E01" / "public_spec.json"
    path.write_text(json.dumps({"io": [*IO, {"address": "Y99"}]}))
    with pytest.raises(PublicInputError, match="hash mismatch"):
        load_public_io("MAT-E01", fake_plcworld)


def test_no_spec_is_refused(fake_plcworld: Path) -> None:
    with pytest.raises(PublicInputError):
        load_public_io("MAT-E01", fake_plcworld)


def _bool_out(address: str, meaning: str) -> PublicSignal:
    return PublicSignal(address, "output", "BOOL", meaning)


def test_completion_flag_rule() -> None:
    y2 = _bool_out("Y2", "Function result retention.")
    assert completion_flag((_bool_out("Y20", "grip"), y2)) == "Y2"
    # Y2 must be a BOOL output.
    assert completion_flag((PublicSignal("Y2", "input", "BOOL", "x"),)) is None
    # Without Y2: the one BOOL output whose meaning starts with the word "complete".
    hard = (_bool_out("Y14", "complete."), _bool_out("Y15", "completed_count_reset"))
    assert completion_flag(hard) == "Y14"
    assert completion_flag((_bool_out("Y14", "complete."), _bool_out("Y1B", "Complete"))) is None
    assert completion_flag((PublicSignal("X21", "input", "BOOL", "complete"),)) is None


@pytest.mark.integration
@needs_plcworld
def test_every_task_has_a_public_io_table_and_one_completion_flag() -> None:
    assert PLCWORLD is not None
    tasks = json.loads((PLCWORLD / "inputs" / "manifest.json").read_text())["tasks"]
    flags = {t: completion_flag(load_public_io(t, PLCWORLD)) for t in tasks}
    assert len(flags) == 100 and None not in flags.values()
    assert flags["MAT-E01"] == "Y2" and flags["MOT-E14"] == "Y2"
    assert flags["MAT-H01"] == "Y14" and flags["MAT-M18"] == "Y17"
