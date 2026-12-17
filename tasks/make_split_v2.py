"""Make split v2 from split v1 and the plant clusters (docs/split-v2-rule.md, amendment 1).

Dev is split v1's dev, unchanged. Test is split v1's test minus the quarantined tasks: the
test members of every plant cluster that also has a dev member. Nothing is moved or redrawn.
Quarantined tasks stay locked like test and are reported as a labelled secondary set.

Usage (from the repo root, no PLCWorld needed):

    uv run python tasks/make_split_v2.py

Inputs: tasks/split-v1.json and tasks/plant-clusters-v2.json (from tasks/plant_clusters.py).
Changing either input or the floor means a new dataset version (CLAUDE.md, rule 3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DATASET_VERSION = "split-v2"
FLOOR = 50
HERE = Path(__file__).resolve().parent
SPLIT_V1 = HERE / "split-v1.json"
CLUSTERS = HERE / "plant-clusters-v2.json"
OUT = HERE / "split-v2.json"

# Amendment 1 confirming check (tasks/check_calibration_reads.py, 17 Dec 2026): test tasks
# whose plant is the same class, reading the same shared calibration values, as a dev task's
# plant. MAT-M07 and dev MAT-E03 (5 keys); MAT-M03 and MAT-E05 and dev MAT-M04 (14 of 14).
# A named sensitivity set only; the primary list is unchanged.
CALIBRATION_MATCH = ("MAT-E05", "MAT-M03", "MAT-M07")

_SUITES = {"MAT": "material", "MOT": "motion"}
_TIERS = {"E": "easy", "M": "medium", "H": "hard"}


def stratum(task_id: str) -> str:
    """Family/tier from a PLCWorld task id, e.g. MAT-E03 -> material/easy."""
    suite, rest = task_id.split("-", 1)
    return f"{_SUITES[suite]}/{_TIERS[rest[0]]}"


def quarantine(shared: dict[str, list[str]], dev: list[str], test: list[str]) -> list[str]:
    """Test members of every shared cluster that also has a dev member (rule part b)."""
    dev_set, test_set = set(dev), set(test)
    out = {t for members in shared.values() if dev_set & set(members) for t in members}
    return sorted(out & test_set)


def strata_counts(parts: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    keys = sorted({stratum(t) for ids in parts.values() for t in ids})
    return {k: {p: sum(stratum(t) == k for t in ids) for p, ids in parts.items()} for k in keys}


def make_split_v2(v1: dict[str, Any], clusters: dict[str, Any]) -> dict[str, Any]:
    dev, test_v1 = list(v1["dev"]), list(v1["test"])
    q = quarantine(clusters["shared"], dev, test_v1)
    q_original = quarantine(clusters["original_rule"]["shared"], dev, test_v1)
    if q != clusters["quarantine"] or q_original != clusters["original_rule"]["quarantine"]:
        raise ValueError("quarantine lists disagree with tasks/plant-clusters-v2.json")
    test = sorted(set(test_v1) - set(q))
    if len(test) < FLOOR:
        raise ValueError(f"test would have {len(test)} tasks, below the floor of {FLOOR}: stop")
    strict = sorted(set(test_v1) - set(q_original))
    calibration_match = sorted(set(test) - set(CALIBRATION_MATCH))
    return {
        "dataset_version": DATASET_VERSION,
        "derived_from": v1["dataset_version"],
        "plcworld_commit": v1["plcworld_commit"],
        "plcworld_manifest_version": v1["plcworld_manifest_version"],
        "seed": v1["seed"],
        "rule": "docs/split-v2-rule.md as changed by docs/split-v2-amendment-1.md",
        "note": (
            "Our own split of PLCWorld, not an official PLCWorld split. Quarantine tasks are "
            "locked like test, run alongside test and reported as a labelled secondary set."
        ),
        "floor": FLOOR,
        "counts": {
            "tasks": {"dev": len(dev), "test": len(test), "quarantine": len(q)},
            "sensitivity": {
                "full60": len(test_v1),
                "strict40": len(strict),
                "calibration_match": len(calibration_match),
            },
        },
        "strata": {
            "v1": strata_counts({"dev": dev, "test": test_v1}),
            "v2": strata_counts({"dev": dev, "test": test, "quarantine": q}),
        },
        "dev": sorted(dev),
        "test": test,
        "quarantine": q,
        "sensitivity_sets": {
            "full60": sorted(test_v1),
            "strict40": strict,
            "calibration_match": calibration_match,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    v1 = json.loads(SPLIT_V1.read_text(encoding="utf-8"))
    clusters = json.loads(CLUSTERS.read_text(encoding="utf-8"))
    out = make_split_v2(v1, clusters)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}: {out['counts']}")


if __name__ == "__main__":
    main()
