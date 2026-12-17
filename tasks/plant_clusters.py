"""Group PLCWorld tasks into plant clusters, by the test in docs/split-v2-rule.md (part a)
as changed by docs/split-v2-amendment-1.md.

Two tasks share a plant if they resolve to the same plant model package (their own package,
a legacy package, or a declared parent) or if a plant model file of the same name has the
same SHA-256. Clusters are the connected groups of tasks (union-find).

The amended rule (primary) hashes plant.json and mechanism-contract.json. The rule as first
written also hashed calibration.json; it is kept as "original_rule" in the output, so the
strict 40-task sensitivity set can be rebuilt. Both quarantine lists are recorded: the test
members of every cluster that also has a dev member (rule part b), using tasks/split-v1.json.

Usage (from the repo root):

    uv run python tasks/plant_clusters.py --plcworld .cache/plcworld

Only task IDs and cluster ids are written. No PLCWorld file contents, paths or hashes are.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

PLCWORLD_COMMIT = "85e3537"
OUT = Path(__file__).with_name("plant-clusters-v2.json")
LINEAGE_KEYS = ("parent_path", "source_task", "parent_medium", "legacy_package")
SPLIT_V1 = Path(__file__).with_name("split-v1.json")
# Amendment 1 (17 Dec 2026): calibration.json no longer counts as a plant file.
PLANT_FILES = ("plant.json", "mechanism-contract.json")
PLANT_FILES_ORIGINAL = ("plant.json", "mechanism-contract.json", "calibration.json")
# A Motion package path tasks/mot_v07_d08_<name> is the package of internal id MOT-V07-D08.
_MOTION_PATH = re.compile(r"^tasks/mot_v(\d+)_d(\d+)(?:_|$)")


def _package_key(group: str, path: str) -> str:
    """One key per package: Motion medium paths and their internal ids collapse together."""
    m = _MOTION_PATH.match(path)
    if m:
        return f"motion-internal:MOT-V{int(m.group(1)):02d}-D{int(m.group(2)):02d}"
    return f"package:{group}:{path.rstrip('/')}"


def _walk(obj: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k), v
            yield from _walk(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk(item)


def _package_dirs(
    evaluator: Path, task: dict[str, Any], common: dict[str, Any] | None
) -> list[tuple[str, str, Path]]:
    """(group, package path, directory) for every package of a task (rule part a.1)."""
    backend = str(task["backend"])
    out: list[tuple[str, str, Path]] = []
    if backend == "common":
        if common is None:
            raise ValueError(f"{task['id']} is not in evaluator/common/manifest.json")
        group = str(common["group"])
        root = evaluator / "common" / "groups" / group / "runtime"
        paths = [str(common["package"]), str(task["package"])]
        for key in ("legacy_package",):
            if common.get(key):
                paths.append(str(common[key]))
        hard = common.get("hard_policy")
        if isinstance(hard, dict) and hard.get("package"):
            paths.append(str(hard["package"]))
        entry = common.get("original_entry")
        if isinstance(entry, dict) and entry.get("task_path"):
            paths.append(str(entry["task_path"]))
    else:
        group = backend
        root = evaluator / backend
        paths = [str(task["package"])]
    for p in dict.fromkeys(paths):
        out.append((group, p, root / p))
    return out


def task_keys(
    evaluator: Path,
    task: dict[str, Any],
    common: dict[str, Any] | None,
    plant_files: tuple[str, ...] = PLANT_FILES,
) -> set[str]:
    """All plant keys of one task: packages, declared parents and plant file hashes."""
    keys: set[str] = set()
    for group, path, directory in _package_dirs(evaluator, task, common):
        if not directory.is_dir():
            raise FileNotFoundError(f"{task['id']}: package {path} not found in {group}")
        keys.add(_package_key(group, path))
        for json_file in sorted(directory.rglob("*.json")):
            data = json.loads(json_file.read_text(encoding="utf-8"))
            for key, value in _walk(data):
                if key not in LINEAGE_KEYS or not isinstance(value, str):
                    continue
                if key == "parent_medium":
                    keys.add(f"motion-internal:{value}")
                else:
                    keys.add(_package_key(group, value))
        for name in plant_files:
            f = directory / name
            if f.is_file():
                keys.add(f"sha256:{name}:{hashlib.sha256(f.read_bytes()).hexdigest()}")
    return keys


def cluster_tasks(task_to_keys: dict[str, set[str]]) -> list[list[str]]:
    """Connected groups of tasks that share any key, each sorted, sorted by first member."""
    parent = {t: t for t in task_to_keys}

    def find(t: str) -> str:
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    owner: dict[str, str] = {}
    for t in sorted(task_to_keys):
        for k in task_to_keys[t]:
            if k in owner:
                a, b = find(owner[k]), find(t)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                owner[k] = t
    groups: dict[str, list[str]] = defaultdict(list)
    for t in task_to_keys:
        groups[find(t)].append(t)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def quarantine(groups: dict[str, list[str]], split: dict[str, Any]) -> list[str]:
    """Rule part b: test members of every cluster that also has a dev member."""
    dev, test = set(split["dev"]), set(split["test"])
    out: list[str] = []
    for members in groups.values():
        if dev & set(members):
            out += [t for t in members if t in test]
    return sorted(out)


def _clusters(
    evaluator: Path,
    tasks: list[dict[str, Any]],
    common: dict[str, dict[str, Any]],
    plant_files: tuple[str, ...],
    split: dict[str, Any],
) -> dict[str, Any]:
    keys = {
        str(t["id"]): task_keys(evaluator, t, common.get(str(t["id"])), plant_files) for t in tasks
    }
    groups = cluster_tasks(keys)
    clusters = {f"P{i + 1:03d}": g for i, g in enumerate(groups)}
    shared = {c: g for c, g in clusters.items() if len(g) > 1}
    return {
        "plant_files": list(plant_files),
        "counts": {
            "tasks": len(keys),
            "clusters": len(clusters),
            "shared_plant_clusters": len(shared),
        },
        "shared": shared,
        "quarantine": quarantine(shared, split),
        "task_cluster": dict(sorted((t, c) for c, g in clusters.items() for t in g)),
    }


def audit(plcworld: Path, split_v1: Path = SPLIT_V1) -> dict[str, Any]:
    evaluator = plcworld / "evaluator"
    manifest = json.loads((evaluator / "manifest.json").read_text(encoding="utf-8"))
    common_manifest = json.loads(
        (evaluator / "common" / "manifest.json").read_text(encoding="utf-8")
    )
    common = {str(t["id"]): t for t in common_manifest["tasks"]}
    split = json.loads(split_v1.read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    return {
        "plcworld_commit": PLCWORLD_COMMIT,
        "plcworld_manifest_version": manifest.get("version"),
        "rule": "docs/split-v2-rule.md as changed by docs/split-v2-amendment-1.md",
        "note": "Plant clusters of PLCWorld tasks. Task IDs and our own cluster ids only.",
        **_clusters(evaluator, tasks, common, PLANT_FILES, split),
        "original_rule": {
            "rule": "docs/split-v2-rule.md as first written (calibration.json counted)",
            **_clusters(evaluator, tasks, common, PLANT_FILES_ORIGINAL, split),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plcworld", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = audit(args.plcworld)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}: {out['counts']}")


if __name__ == "__main__":
    main()
