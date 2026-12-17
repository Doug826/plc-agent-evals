"""Checks on the committed splits (tasks/split-v1.json and tasks/split-v2.json)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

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


# Split v2 (docs/split-v2-rule.md, docs/split-v2-amendment-1.md).

ROOT = Path(__file__).resolve().parents[1]
SPLIT_V2 = ROOT / "tasks" / "split-v2.json"
_spec = importlib.util.spec_from_file_location("make_split_v2", ROOT / "tasks" / "make_split_v2.py")
assert _spec and _spec.loader
make_v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_v2)


def load_v2() -> dict[str, Any]:
    return json.loads(SPLIT_V2.read_text(encoding="utf-8"))


def test_v2_dev_is_v1_dev_unchanged() -> None:
    assert load_v2()["dev"] == load()["dev"]


def test_v2_is_v1_test_minus_quarantine() -> None:
    v1, v2 = load(), load_v2()
    test, q = set(v2["test"]), set(v2["quarantine"])
    assert not test & q and not (test | q) & set(v2["dev"])
    assert test | q == set(v1["test"])  # type: ignore[arg-type]
    assert v2["quarantine"] == ["MAT-E09", "MAT-E12", "MAT-M09", "MAT-M10", "MOT-E04", "MOT-M03"]


def test_v2_counts_and_floor() -> None:
    v2 = load_v2()
    assert v2["dataset_version"] == "split-v2" and v2["derived_from"] == "split-v1"
    assert v2["counts"]["tasks"] == {"dev": 40, "test": 54, "quarantine": 6}
    assert v2["counts"]["sensitivity"] == {"full60": 60, "strict40": 40, "calibration_match": 51}
    assert len(v2["test"]) >= v2["floor"] == 50
    assert v2["sensitivity_sets"]["full60"] == load()["test"]
    assert set(v2["test"]) <= set(v2["sensitivity_sets"]["full60"])
    assert set(v2["sensitivity_sets"]["strict40"]) <= set(v2["test"])
    assert set(v2["sensitivity_sets"]["calibration_match"]) <= set(v2["test"])


def test_v2_strata_add_up() -> None:
    v2 = load_v2()
    assert v2["strata"]["v1"] == load()["strata"]
    for key, counts in v2["strata"]["v2"].items():
        assert counts["dev"] == v2["strata"]["v1"][key]["dev"]
        assert counts["test"] + counts["quarantine"] == v2["strata"]["v1"][key]["test"]
    assert v2["strata"]["v2"]["material/easy"] == {"dev": 6, "test": 7, "quarantine": 2}


def test_v2_is_reproducible_from_v1_and_clusters() -> None:
    clusters = json.loads((ROOT / "tasks" / "plant-clusters-v2.json").read_text(encoding="utf-8"))
    assert make_v2.make_split_v2(load(), clusters) == load_v2()


def test_v2_stops_below_floor() -> None:
    v1 = load()
    clusters = json.loads((ROOT / "tasks" / "plant-clusters-v2.json").read_text(encoding="utf-8"))
    strict = clusters["original_rule"]
    clusters = {**clusters, "shared": strict["shared"], "quarantine": strict["quarantine"]}
    with pytest.raises(ValueError, match="floor"):
        make_v2.make_split_v2(v1, clusters)
