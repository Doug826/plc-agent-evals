"""Result cache interface. Doug writes the real cache and the key function.

sim.run() calls get() before running and put() only for status "ok". It only
computes a key when a real cache (anything other than NullCache) is passed.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from sim.models import RunResult


class ResultCache(Protocol):
    def get(self, key: str) -> RunResult | None: ...

    def put(self, key: str, result: RunResult) -> None: ...


class NullCache:
    """Caches nothing. The default for sim.run()."""

    def get(self, key: str) -> RunResult | None:
        return None

    def put(self, key: str, result: RunResult) -> None:
        return None


# Part of every key: bump when the stored RunResult changes shape. Changes to
# _runner.py are picked up automatically through its hash.
CACHE_SCHEMA = 1
DATASET_VERSION = "split-v1"


def _canonical(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


@functools.lru_cache(maxsize=1)
def _runner_sha256() -> str:
    # Changes to the code that drives PLCWorld change the key automatically.
    return hashlib.sha256((Path(__file__).parent / "_runner.py").read_bytes()).hexdigest()


def _plcworld_version() -> str:
    # Imported here because sim.wrapper imports this module.
    from sim.config import SimConfig
    from sim.wrapper import plcworld_commit

    commit = plcworld_commit(SimConfig.from_env())
    if not commit:
        raise RuntimeError(
            "cache_key needs the PLCWorld commit: set PLCWORLD_COMMIT or point "
            "PLCWORLD_DIR at a git clone. Refusing to make a key without it."
        )
    return commit


def cache_key(
    program: str,
    task_id: str,
    condition: int | Mapping[str, Any],
    *,
    plcworld_version: str | None = None,
    dataset_version: str = DATASET_VERSION,
) -> str:
    """Return the sha256 hex cache key for one run.

    The program is hashed exactly as given (no whitespace normalising).
    """
    if not isinstance(program, str) or not isinstance(task_id, str):
        raise TypeError("program and task_id must be str")
    if isinstance(condition, bool):  # bool is an int in Python; True is not index 1
        raise TypeError("condition must be an official index (int) or a scenario dict")
    if isinstance(condition, int):
        if condition < 0:
            raise ValueError("an official condition index cannot be negative")
        # Tagged by kind so official index 0 and a custom copy of it never share a key.
        cond: dict[str, Any] = {"kind": "official", "index": condition}
    elif isinstance(condition, Mapping):
        try:
            scenario = json.loads(_canonical(dict(condition)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"a custom scenario must be plain JSON: {exc}") from exc
        cond = {"kind": "custom", "scenario": scenario}
    else:
        raise TypeError("condition must be an official index (int) or a scenario dict")

    # Hashed as one JSON object: gluing strings together would let different
    # inputs collide ("AB" + "C" == "A" + "BC").
    payload = {
        "schema": CACHE_SCHEMA,
        "dataset": dataset_version,
        "plcworld": plcworld_version or _plcworld_version(),
        "runner": _runner_sha256(),
        "task": task_id,
        "condition": cond,
        "program_sha256": hashlib.sha256(program.encode("utf-8")).hexdigest(),
    }
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
