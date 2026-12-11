"""Grader-side task facts read from PLCWorld's evaluator manifest. Never for the agent."""

from __future__ import annotations

import json

from sim.config import SimConfig


def official_condition_count(task_id: str, config: SimConfig | None = None) -> int:
    """Number of official conditions PLCWorld registers for `task_id`."""
    config = config or SimConfig.from_env()
    manifest = json.loads(
        (config.plcworld_dir / "evaluator" / "manifest.json").read_text(encoding="utf-8")
    )
    rows = {r["id"]: r for r in manifest["tasks"]}
    if task_id not in rows:
        raise KeyError(f"unknown task: {task_id}")
    return int(rows[task_id]["conditions"])
