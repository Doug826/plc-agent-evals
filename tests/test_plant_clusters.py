"""Checks on the plant cluster audit (tasks/plant_clusters.py, docs/split-v2-rule.md)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import check_calibration_reads as ccr
import make_split_v2
import plant_clusters as pc
import pytest

ROOT = Path(__file__).resolve().parents[1]
CLUSTERS = ROOT / "tasks" / "plant-clusters-v2.json"

_DIR = os.environ.get("PLCWORLD_DIR")


def test_motion_path_and_internal_id_are_one_key() -> None:
    assert pc._package_key("motion-core", "tasks/mot_v07_d08_gear") == "motion-internal:MOT-V07-D08"
    assert pc._package_key("material-core", "tasks/mat_v7_d15_selective").startswith("package:")


def test_cluster_tasks_is_transitive() -> None:
    groups = pc.cluster_tasks({"A": {"k1"}, "B": {"k1", "k2"}, "C": {"k2"}, "D": {"k3"}})
    assert groups == [["A", "B", "C"], ["D"]]


def test_quarantine_takes_test_members_of_mixed_clusters_only() -> None:
    split = {"dev": ["D1", "D2"], "test": ["T1", "T2", "T3"]}
    groups = {"P1": ["D1", "T1"], "P2": ["T2", "T3"], "P3": ["D2"]}
    assert pc.quarantine(groups, split) == ["T1"]


def test_committed_file_covers_every_task_once() -> None:
    data = json.loads(CLUSTERS.read_text(encoding="utf-8"))
    split = json.loads((ROOT / "tasks" / "split-v1.json").read_text(encoding="utf-8"))
    for section in (data, data["original_rule"]):
        assert set(section["task_cluster"]) == set(split["dev"]) | set(split["test"])
        for cid, members in section["shared"].items():
            assert len(members) > 1
            assert all(section["task_cluster"][t] == cid for t in members)
        assert section["quarantine"] == pc.quarantine(section["shared"], split)


def test_amended_rule_drops_calibration_only() -> None:
    data = json.loads(CLUSTERS.read_text(encoding="utf-8"))
    assert data["plant_files"] == ["plant.json", "mechanism-contract.json"]
    assert data["original_rule"]["plant_files"] == data["plant_files"] + ["calibration.json"]
    # The original rule only adds links, so its quarantine contains the amended one.
    assert set(data["quarantine"]) <= set(data["original_rule"]["quarantine"])


def test_committed_file_holds_no_plcworld_paths_or_hashes() -> None:
    text = CLUSTERS.read_text(encoding="utf-8")
    assert "tasks/" not in text and "sha256" not in text and "mat_" not in text


@pytest.mark.integration
@pytest.mark.skipif(
    not _DIR or not (Path(_DIR) / "evaluator" / "manifest.json").is_file(),
    reason="PLCWORLD_DIR is not set or does not hold a PLCWorld clone",
)
def test_audit_regenerates_committed_file() -> None:
    out = pc.audit(Path(str(_DIR)))
    assert out == json.loads(CLUSTERS.read_text(encoding="utf-8"))


@pytest.mark.integration
@pytest.mark.skipif(
    not _DIR or not (Path(_DIR) / "evaluator" / "manifest.json").is_file(),
    reason="PLCWORLD_DIR is not set or does not hold a PLCWorld clone",
)
def test_calibration_check_reproduces_calibration_match() -> None:
    split = json.loads((ROOT / "tasks" / "split-v2.json").read_text(encoding="utf-8"))
    pairs = ccr.calibration_pairs(Path(str(_DIR)), json.loads(CLUSTERS.read_text("utf-8")))
    assert ccr.calibration_match(pairs, split) == list(make_split_v2.CALIBRATION_MATCH)


def test_calibration_match_rule() -> None:
    split = {"dev": ["D"], "test": ["T1", "T2", "T3"], "quarantine": ["Q"]}
    pairs = [
        ccr.Pair("D", "T1", True, ("k",), 3),  # same class, shared key: match
        ccr.Pair("D", "T2", False, ("k",), 3),  # different class
        ccr.Pair("T3", "D", True, (), 3),  # no shared key
        ccr.Pair("Q", "D", True, ("k",), 3),  # quarantined already
    ]
    assert ccr.calibration_match(pairs, split) == ["T1"]
