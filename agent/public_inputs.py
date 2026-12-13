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
import re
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


def _sealed_manifest(inputs_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """(seal, manifest), with the manifest checked against the seal."""
    seal: dict[str, Any] = json.loads(_read_inside(inputs_dir, "input-seal.json"))
    manifest_bytes = _read_inside(inputs_dir, "manifest.json")
    if _sha256(manifest_bytes) != seal.get("manifest.json"):
        raise PublicInputError("inputs/manifest.json does not match inputs/input-seal.json")
    return seal, json.loads(manifest_bytes)


def load_public_task(task_id: str, plcworld_dir: Path) -> PublicTask:
    """System instructions and user prompt for `task_id`, hash-checked."""
    inputs_dir = (plcworld_dir / "inputs").resolve()
    seal, manifest = _sealed_manifest(inputs_dir)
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


@dataclass(frozen=True)
class PublicSignal:
    """One row of a task's published I/O table."""

    address: str  # e.g. "X10", "Y2", "D20"
    direction: str  # "input" or "output"
    type: str  # "BOOL", "INT" or "DINT"
    meaning: str


def load_public_io(task_id: str, plcworld_dir: Path) -> tuple[PublicSignal, ...]:
    """The task's I/O table, in published order.

    Read from inputs/<task>/public_spec.json (hash-checked against inputs/manifest.json),
    and every row is checked to appear, with the same type and direction, in the I/O
    table of the user prompt the agent reads ("| X10 | BOOL | input | ..."). So nothing
    here is a name the agent has not already been shown.
    """
    inputs_dir = (plcworld_dir / "inputs").resolve()
    _seal, manifest = _sealed_manifest(inputs_dir)
    task = manifest.get("tasks", {}).get(task_id)
    if task is None or "public_spec" not in task:
        raise PublicInputError(f"no public I/O table for task: {task_id}")
    spec = json.loads(
        _verified(inputs_dir, str(task["public_spec"]), str(task["public_spec_sha256"]))
    )
    prompt = load_public_task(task_id, plcworld_dir).user
    signals: list[PublicSignal] = []
    for row in spec.get("io", []):
        signal = PublicSignal(
            address=str(row["address"]),
            direction=str(row["direction"]),
            type=str(row["type"]),
            meaning=str(row.get("meaning", "")),
        )
        # The prompt's I/O table row: "| X10 | BOOL | input | ... |".
        row_pattern = r"^\|\s*{}\s*\|\s*{}\s*\|\s*{}\s*\|".format(
            *(re.escape(x) for x in (signal.address, signal.type, signal.direction))
        )
        if signal.direction not in ("input", "output") or not re.search(
            row_pattern, prompt, re.MULTILINE
        ):
            raise PublicInputError(f"{task_id}: {signal.address} is not declared in the prompt")
        signals.append(signal)
    return tuple(signals)


def completion_flag(signals: tuple[PublicSignal, ...]) -> str | None:
    """The address of the task's completion output, from the public I/O table alone.

    Rule: Y2 if it is a BOOL output (every Easy and Medium task, and the Motion Hard
    tasks, where its meaning is "Completion claim", "completion", "result" or similar);
    otherwise the one BOOL output whose meaning starts with the word "complete" (Material
    Hard tasks and MAT-M18, e.g. Y14 "complete."). None if neither finds exactly one.
    Checked against the completion address in every common-backend task's evaluator
    binding at PLCWorld 85e3537 (85 of 85 agree); that check is not repeated at run time.
    """
    bool_outputs = [s for s in signals if s.direction == "output" and s.type == "BOOL"]
    if any(s.address == "Y2" for s in bool_outputs):
        return "Y2"
    named = [s.address for s in bool_outputs if re.match(r"complete\b", s.meaning.strip().lower())]
    return named[0] if len(named) == 1 else None
