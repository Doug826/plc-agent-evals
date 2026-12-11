"""Read a task's PUBLIC model inputs from the PLCWorld clone, and nothing else.

Only files under <PLCWORLD_DIR>/inputs/ are read: the shared system instructions
and the task's user prompt (which already contains the I/O declaration skeleton).
These are the frozen inputs PLCWorld's scripts/generate_once.py sends to a model,
and each is checked against the hashes in inputs/manifest.json and
inputs/input-seal.json. No evaluator file, contract, scenario or condition is
opened here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class PublicInputError(Exception):
    pass


@dataclass(frozen=True)
class PublicTask:
    task_id: str
    system: str
    user: str
    system_sha256: str
    user_sha256: str
    inputs_version: str


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_inside(inputs_dir: Path, relative: str) -> bytes:
    path = (inputs_dir / relative).resolve()
    if not path.is_relative_to(inputs_dir):
        raise PublicInputError(f"refusing to read outside inputs/: {relative}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise PublicInputError(f"cannot read {relative}: {exc}") from exc


def _verified(inputs_dir: Path, relative: str, expected: str) -> str:
    data = _read_inside(inputs_dir, relative)
    if _sha256(data) != expected:
        raise PublicInputError(f"hash mismatch for inputs/{relative}")
    return data.decode("utf-8")


def load_public_task(task_id: str, plcworld_dir: Path) -> PublicTask:
    """System instructions and user prompt for `task_id`, hash-checked."""
    inputs_dir = (plcworld_dir / "inputs").resolve()
    seal: dict[str, Any] = json.loads(_read_inside(inputs_dir, "input-seal.json"))
    manifest_bytes = _read_inside(inputs_dir, "manifest.json")
    if _sha256(manifest_bytes) != seal.get("manifest.json"):
        raise PublicInputError("inputs/manifest.json does not match inputs/input-seal.json")
    manifest: dict[str, Any] = json.loads(manifest_bytes)
    task = manifest.get("tasks", {}).get(task_id)
    if task is None:
        raise PublicInputError(f"unknown task: {task_id}")
    system_sha = str(seal["system-instructions.txt"])
    system = _verified(inputs_dir, "system-instructions.txt", system_sha)
    user = _verified(inputs_dir, str(task["input"]), str(task["input_sha256"]))
    return PublicTask(
        task_id=task_id,
        system=system,
        user=user,
        system_sha256=system_sha,
        user_sha256=str(task["input_sha256"]),
        inputs_version=str(manifest.get("version")),
    )
