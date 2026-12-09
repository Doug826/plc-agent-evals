"""Checks on the committed dev/test split (tasks/split-v1.json)."""

from __future__ import annotations

import json
from pathlib import Path

SPLIT = Path(__file__).resolve().parents[1] / "tasks" / "split-v1.json"


def load() -> dict[str, object]:
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def test_sizes_and_disjoint() -> None:
    split = load()
    dev = set(split["dev"])  # type: ignore[arg-type]
    test = set(split["test"])  # type: ignore[arg-type]
    assert len(dev) == 40
    assert len(test) == 60
    assert not dev & test


def test_every_stratum_is_40_percent_dev() -> None:
    strata = load()["strata"]
    assert isinstance(strata, dict)
    assert len(strata) == 6
    for counts in strata.values():
        total = counts["dev"] + counts["test"]
        assert counts["dev"] == round(0.4 * total)


def test_prefixes_match_suites() -> None:
    split = load()
    ids = list(split["dev"]) + list(split["test"])  # type: ignore[arg-type]
    assert all(i.startswith(("MAT-", "MOT-")) for i in ids)
