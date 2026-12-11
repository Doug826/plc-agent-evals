"""Shared fixtures (a fake PLCWorld folder with public inputs and hidden canaries) and
pytest hooks. Under REQUIRE_PLCWORLD=1 (set by `make ci`) any skip is a failure, and the
session fails unless integration tests actually ran and passed."""

from __future__ import annotations

import hashlib
import json
import os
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


_REQUIRED = os.environ.get("REQUIRE_PLCWORLD") == "1"


def pytest_sessionstart(session: pytest.Session) -> None:
    if not _REQUIRED:
        return
    d = os.environ.get("PLCWORLD_DIR")
    if not d or not (Path(d) / "evaluator" / "evaluate.py").is_file():
        pytest.exit(
            "REQUIRE_PLCWORLD=1 but PLCWORLD_DIR is unset or is not a PLCWorld clone",
            returncode=3,
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):  # type: ignore[no-untyped-def]
    outcome = yield
    rep = outcome.get_result()
    if _REQUIRED and rep.skipped:
        rep.outcome = "failed"
        rep.longrepr = f"REQUIRE_PLCWORLD=1: no test may skip ({rep.longrepr})"
    if rep.when == "call" and rep.passed and item.get_closest_marker("integration"):
        _passed_integration.append(item.nodeid)


_passed_integration: list[str] = []


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if _REQUIRED and exitstatus == 0 and not _passed_integration:
        session.exitstatus = 1
        print("\nREQUIRE_PLCWORLD=1: no integration test ran and passed")
