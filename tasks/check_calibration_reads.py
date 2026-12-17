"""Confirming check from docs/split-v2-amendment-1.md, printed only (nothing is written).

For each pair of Material tasks linked only by a shared calibration.json, list the plant
class each task builds and the calibration keys both plants can read. Easy tasks build their
parent's plant. Static check: string literals in the plant class, its bases and
material_inventory.Base, intersected with the calibration keys. It is an upper bound: mode
branches inside one class are not separated, and scenario parameters are not looked at.

Usage:
    uv run python tasks/check_calibration_reads.py <plcworld> \
        tasks/plant-clusters-v2.json tasks/split-v2.json
"""

import ast
import hashlib
import itertools
import json
import sys
from pathlib import Path

RT = Path(sys.argv[1]) / "evaluator/common/groups/material-core/runtime"
clusters = json.load(open(sys.argv[2]))
split = json.load(open(sys.argv[3]))
MOD = {
    "material_extension_standard": "material_extension_standard.py",
    "material_extension_advanced": "material_extension_advanced.py",
    "material_redesign": "material_redesign.py",
}


def classes(path):
    tree = ast.parse(path.read_text())
    return {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}, tree


def literals(node):
    return {
        n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }


inv, _ = classes(RT / "material_inventory.py")


def plant_class(pkg):
    plant = json.load(open(RT / pkg / "plant.json"))
    it = plant["interactions"][0]
    kind, mode = it["kind"], it.get("mode")
    cls, tree = classes(RT / MOD[kind])
    if kind == "material_redesign":
        name = {"buffer": "BufferPlant", "stack": "StackPlant"}.get(mode, "MaterialRedesignPlant")
    else:
        assign = [
            n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "PLANTS"
        ][0]
        v = assign.value
        if isinstance(v, ast.Dict):
            m = {k.value: x.id for k, x in zip(v.keys, v.values, strict=True)}
        else:
            m = {k.arg: k.value.id for k in v.keywords}
        name = m[mode]
    keys = set()
    todo = [name]
    while todo:
        n = todo.pop()
        node = cls.get(n) or inv.get(n)
        if node is None:
            continue
        keys |= literals(node)
        todo += [b.id for b in node.bases if isinstance(b, ast.Name)]
    return f"{kind}:{name}", mode, keys


common = {
    t["id"]: t
    for t in json.load(open(Path(sys.argv[1]) / "evaluator/common/manifest.json"))["tasks"]
}


def pkg_of(tid):
    p = common[tid]["package"]
    if tid.startswith("MAT-E"):  # Easy tasks build their parent's plant
        p = json.load(open(RT / p / "calibration.json"))["parent_path"]
    return p


groups = {}
for tid in common:
    if not tid.startswith("MAT-"):
        continue
    f = RT / pkg_of(tid) / "calibration.json"
    if f.is_file():
        groups.setdefault(hashlib.sha256(f.read_bytes()).hexdigest(), []).append(tid)
amended = clusters["task_cluster"]
side = (
    {t: "dev" for t in split["dev"]}
    | {t: "test" for t in split["test"]}
    | {t: "quar" for t in split["quarantine"]}
)
for ts in groups.values():
    if len({amended[t] for t in ts}) < 2:
        continue
    cal = json.load(open(RT / pkg_of(ts[0]) / "calibration.json"))
    ck = set(cal) - {"provenance"}
    info = {t: plant_class(pkg_of(t)) for t in ts}
    for a, b in itertools.combinations(sorted(ts), 2):
        if amended[a] == amended[b]:
            continue
        ca, ma, ka = info[a]
        cb, mb, kb = info[b]
        both = sorted(ka & kb & ck)
        print(
            f"{a}({side[a]},{ma}) {b}({side[b]},{mb}) same_class={ca == cb}",
            f"shared_keys={len(both)}/{len(ck)} {both}",
        )
