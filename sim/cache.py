"""Result cache interface. Doug writes the real cache and the key function.

sim.run() calls get() before running and put() only for status "ok". It only
computes a key when a real cache (anything other than NullCache) is passed.
"""

from __future__ import annotations

from collections.abc import Mapping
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


def cache_key(program: str, task_id: str, condition: int | Mapping[str, Any]) -> str:
    """Return the cache key for one run. TO BE WRITTEN BY DOUG.

    Requirements:

    - A hash (e.g. sha256 hex) over the program text, the task ID and the condition.
    - Condition: the official index for official conditions; for a custom scenario,
      a canonical serialisation (sorted keys, fixed separators) so equal dicts give
      equal keys. Official index 0 and a custom copy of condition 0 must not share
      a key (their raw results differ in scenario_index).
    - Include the dataset version and the PLCWorld version (commit and/or the
      evaluator integration version), so a new release or split never serves stale
      results.
    - Decide and document whether the program is hashed as given or normalised
      (line endings, trailing whitespace); hashing as given is the safe default.
    - Never cache an infra_error: run() already only calls put() for status "ok",
      but the cache itself should refuse one too.
    """
    raise NotImplementedError("cache_key is Doug's to write (CLAUDE.md: Parts Doug writes himself)")
