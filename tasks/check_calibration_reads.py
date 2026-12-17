"""Confirming check under docs/split-v2-amendment-1.md (see docs/split-v2-calibration-check.md).

For each pair of Material tasks linked only by a shared calibration.json, find the plant
class each task builds and the calibration keys both plants can read. Easy tasks build their
parent's plant. Static check: string literals in the plant class, its bases and
material_inventory.Base, intersected with the calibration keys. Mode branches inside one
class are not separated, and scenario parameters are not looked at.

A test task is a calibration match if it pairs with a dev task on the same plant class with
at least one shared key. Prints the pairs and the matches; writes nothing.

Usage:
    uv run python tasks/check_calibration_reads.py <plcworld> \
        tasks/plant-clusters-v2.json tasks/split-v2.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RUNTIME = Path("evaluator/common/groups/material-core/runtime")
MODULES = {
    "material_extension_standard": "material_extension_standard.py",
    "material_extension_advanced": "material_extension_advanced.py",
    "material_redesign": "material_redesign.py",
}


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    same_class: bool
    shared_keys: tuple[str, ...]
    n_keys: int


def _load(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _classes(path: Path) -> tuple[dict[str, ast.ClassDef], ast.Module]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}, tree


def _literals(node: ast.AST) -> set[str]:
    return {
        n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }


def _plants_table(tree: ast.Module) -> dict[str, str]:
    for n in tree.body:
        if (
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id == "PLANTS"
        ):
            v = n.value
            if isinstance(v, ast.Dict):
                return {
                    k.value: x.id  # type: ignore[union-attr]
                    for k, x in zip(v.keys, v.values, strict=True)
                    if isinstance(k, ast.Constant) and isinstance(x, ast.Name)
                }
            if isinstance(v, ast.Call):
                return {str(k.arg): k.value.id for k in v.keywords if isinstance(k.value, ast.Name)}
    raise ValueError("no PLANTS table")


def plant_class(rt: Path, pkg: str) -> tuple[str, set[str]]:
    """(class id, string literals in the class and its bases) for a package's plant."""
    it = _load(rt / pkg / "plant.json")["interactions"][0]
    kind, mode = str(it["kind"]), str(it.get("mode"))
    cls, tree = _classes(rt / MODULES[kind])
    inv, _ = _classes(rt / "material_inventory.py")
    if kind == "material_redesign":
        name = {"buffer": "BufferPlant", "stack": "StackPlant"}.get(mode, "MaterialRedesignPlant")
    else:
        name = _plants_table(tree)[mode]
    keys: set[str] = set()
    todo = [name]
    while todo:
        node = cls.get(todo[-1]) or inv.get(todo[-1])
        todo.pop()
        if node is None:
            continue
        keys |= _literals(node)
        todo += [b.id for b in node.bases if isinstance(b, ast.Name)]
    return f"{kind}:{name}", keys


def calibration_pairs(plcworld: Path, clusters: dict[str, Any]) -> list[Pair]:
    rt = plcworld / RUNTIME
    common = {str(t["id"]): t for t in _load(plcworld / "evaluator/common/manifest.json")["tasks"]}

    def pkg_of(tid: str) -> str:
        p = str(common[tid]["package"])
        if tid.startswith("MAT-E"):  # Easy tasks build their parent's plant
            p = str(_load(rt / p / "calibration.json")["parent_path"])
        return p

    groups: dict[str, list[str]] = {}
    for tid in common:
        if tid.startswith("MAT-"):
            f = rt / pkg_of(tid) / "calibration.json"
            if f.is_file():
                groups.setdefault(hashlib.sha256(f.read_bytes()).hexdigest(), []).append(tid)
    cluster = clusters["task_cluster"]
    pairs: list[Pair] = []
    for ts in groups.values():
        if len({cluster[t] for t in ts}) < 2:
            continue
        cal_keys = set(_load(rt / pkg_of(ts[0]) / "calibration.json")) - {"provenance"}
        info = {t: plant_class(rt, pkg_of(t)) for t in ts}
        for a, b in itertools.combinations(sorted(ts), 2):
            if cluster[a] == cluster[b]:
                continue
            (ca, ka), (cb, kb) = info[a], info[b]
            shared = tuple(sorted(ka & kb & cal_keys))
            pairs.append(Pair(a, b, ca == cb, shared, len(cal_keys)))
    return pairs


def calibration_match(pairs: list[Pair], split: dict[str, Any]) -> list[str]:
    """Test tasks paired with a dev task on the same plant class with a shared key."""
    dev, test = set(split["dev"]), set(split["test"])
    out: set[str] = set()
    for p in pairs:
        if not (p.same_class and p.shared_keys):
            continue
        for x, y in ((p.a, p.b), (p.b, p.a)):
            if x in test and y in dev:
                out.add(x)
    return sorted(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plcworld", type=Path)
    parser.add_argument("clusters", type=Path)
    parser.add_argument("split", type=Path)
    args = parser.parse_args()
    split = _load(args.split)
    pairs = calibration_pairs(args.plcworld, _load(args.clusters))
    for p in pairs:
        print(
            f"{p.a} {p.b} same_class={p.same_class} "
            f"shared_keys={len(p.shared_keys)}/{p.n_keys} {list(p.shared_keys)}"
        )
    print("calibration_match:", calibration_match(pairs, split))


if __name__ == "__main__":
    main()
