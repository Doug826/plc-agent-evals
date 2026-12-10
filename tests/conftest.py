"""Shared fixtures: a fake PLCWorld folder with public inputs and hidden canaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

CANARY = "HIDDEN_SCENARIO_CANARY_7f3a"
SYSTEM_TEXT = "You write a PLC control program. (fake system instructions)\n"
USER_TEXT = "# MAT-E01 public prompt\n\nI/O: X10 BOOL input; Y2 BOOL output.\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def fake_plcworld(tmp_path: Path) -> Path:
    """A PLCWorld-shaped folder: public inputs, plus hidden files holding a canary."""
    root = tmp_path / "PLCWorld"
    inputs = root / "inputs"
    task_dir = inputs / "tasks" / "material" / "easy" / "MAT-E01"
    task_dir.mkdir(parents=True)
    (inputs / "system-instructions.txt").write_text(SYSTEM_TEXT)
    (task_dir / "st-generation.user.md").write_text(USER_TEXT)
    # Files the agent must never read, even when they sit next to the prompt.
    (task_dir / "scenarios.json").write_text(json.dumps([{"id": CANARY}]))
    hidden = root / "evaluator" / "tasks" / "material" / "easy" / "MAT-E01"
    hidden.mkdir(parents=True)
    (hidden / "contract.json").write_text(json.dumps({"note": CANARY}))
    (root / "evaluator" / "scenarios.json").write_text(json.dumps({"id": CANARY}))
    manifest = {
        "version": "fake-inputs/1",
        "tasks": {
            "MAT-E01": {
                "input": "tasks/material/easy/MAT-E01/st-generation.user.md",
                "input_sha256": _sha(USER_TEXT.encode()),
            }
        },
    }
    manifest_bytes = json.dumps(manifest).encode()
    (inputs / "manifest.json").write_bytes(manifest_bytes)
    seal = {
        "manifest.json": _sha(manifest_bytes),
        "system-instructions.txt": _sha(SYSTEM_TEXT.encode()),
    }
    (inputs / "input-seal.json").write_text(json.dumps(seal))
    return root
