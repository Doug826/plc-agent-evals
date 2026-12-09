"""Make the dev/test task split for PLCWorld.

Splits by task (never by condition), stratified by suite and difficulty, with a fixed seed.
Each stratum puts round(DEV_FRACTION * n) tasks in dev. PLCWorld has 15/20/15 tasks per tier
in each suite, so 40% gives 6/8/6 per suite: 40 dev and 60 test.

Usage (from the repo root, with PLCWorld cloned next to this repo):

    uv run python tasks/make_split.py --manifest ../PLCWorld/evaluator/manifest.json

Only task IDs and our own split file are written. No PLCWorld task files are copied.
Changing the seed, fraction or output means a new dataset version (see CLAUDE.md, rule 3).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

DATASET_VERSION = "split-v1"
SEED = 20261209
DEV_FRACTION = 0.4
PLCWORLD_COMMIT = "85e3537"


def make_split(tasks: list[dict[str, object]], seed: int = SEED) -> dict[str, list[str]]:
    """Return {"dev": [...], "test": [...]} with sorted task IDs."""
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for task in tasks:
        strata[(str(task["suite"]), str(task["difficulty"]))].append(str(task["id"]))

    rng = random.Random(seed)
    dev: list[str] = []
    test: list[str] = []
    # Sorted strata and sorted IDs, so the result depends only on the seed and the task list.
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        n_dev = round(DEV_FRACTION * len(ids))
        dev += ids[:n_dev]
        test += ids[n_dev:]
    return {"dev": sorted(dev), "test": sorted(test)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("split-v1.json"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks: list[dict[str, object]] = manifest["tasks"]
    split = make_split(tasks)

    info = {str(t["id"]): t for t in tasks}
    strata: dict[str, dict[str, int]] = {}
    conditions = {"dev": 0, "test": 0}
    for part in ("dev", "test"):
        for task_id in split[part]:
            t = info[task_id]
            key = f"{t['suite']}/{t['difficulty']}"
            strata.setdefault(key, {"dev": 0, "test": 0})[part] += 1
            conditions[part] += int(str(t["conditions"]))

    out = {
        "dataset_version": DATASET_VERSION,
        "plcworld_commit": PLCWORLD_COMMIT,
        "plcworld_manifest_version": manifest.get("version"),
        "seed": SEED,
        "dev_fraction": DEV_FRACTION,
        "note": "Our own split of PLCWorld, not an official PLCWorld split.",
        "counts": {"tasks": {k: len(v) for k, v in split.items()}, "conditions": conditions},
        "strata": dict(sorted(strata.items())),
        "dev": split["dev"],
        "test": split["test"],
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}: {out['counts']}")


if __name__ == "__main__":
    main()
