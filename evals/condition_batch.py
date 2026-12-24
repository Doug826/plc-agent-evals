"""The conditions variant C simulated, as one batch for the PLCWorld authors.

    uv run python -m evals.condition_batch bvc-v5/seed-1 bvc-v5/seed-2 bvc-v5/seed-3 \\
        --out batch.json --summary batch.md

Round one of the reference check agreed with the authors on 18 Dec 2026: every
condition C ran is sent to them to run on their (private) reference programs. A correct
program should pass every valid condition, so any failure points at a range rule or
plant issue to fix before the test split is unlocked.

Only calls the simulator ran are taken (not rejected or refused ones), from the chosen
record of each run (as evals.paired_table). Each is rebuilt from its values with
sim.guard.build_condition and checked again with check_condition, so the batch holds the
full scenario that ran. Duplicates within a task are merged, with a count of how many
runs used them. A condition that matches an official one exactly (apart from its id) is
marked, for the overlap analysis the authors asked for; nothing here goes to the agent.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent.models import RunRecord
from evals.paired_table import is_infra, load, select_records
from sim import guard
from sim.config import SimConfig


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _without_id(scenario: dict[str, Any]) -> str:
    return _canonical({k: v for k, v in scenario.items() if k != "id"})


def official_texts(task_id: str, config: SimConfig) -> dict[str, str]:
    """{scenario text without its id: official id} for a task."""
    scenarios = guard._official_scenarios(config.plcworld_dir, task_id)  # pyright: ignore[reportPrivateUsage]
    return {_without_id(s): str(s.get("id", i)) for i, s in enumerate(scenarios)}


def build_batch(records: Sequence[RunRecord], config: SimConfig) -> dict[str, Any]:
    """{"tasks": {task_id: [entry, ...]}, "counts": {...}} for C's chosen records."""
    tasks: dict[str, dict[str, dict[str, Any]]] = {}
    rebuild_failures: list[str] = []
    calls = 0
    for record in records:
        if record.variant != "C" or is_infra(record):
            continue
        for call in record.simulate_log:
            if call.outcome != "ran":
                continue
            calls += 1
            try:
                scenario = guard.build_condition(record.task_id, call.values, config=config)
                guard.check_condition(record.task_id, scenario, config=config)
            except (guard.ConditionRejected, guard.GuardSetupError) as exc:
                rebuild_failures.append(f"{record.task_id} {record.run_id}: {exc}")
                continue
            key = _canonical(scenario)
            entry = tasks.setdefault(record.task_id, {}).setdefault(
                key,
                {
                    "values": call.values,
                    "scenario": scenario,
                    "runs": [],
                    "c_program_outcome": [],
                },
            )
            entry["runs"].append(f"seed {record.seed} run {record.run_id}")
            entry["c_program_outcome"].append(call.agent_outcome)
    out_tasks: dict[str, list[dict[str, Any]]] = {}
    overlap = 0
    for task_id in sorted(tasks):
        officials = official_texts(task_id, config)
        entries = []
        for n, entry in enumerate(tasks[task_id].values(), start=1):
            match = officials.get(_without_id(entry["scenario"]))
            overlap += match is not None
            entries.append(
                {
                    "condition": f"{task_id}-C{n:03d}",
                    **entry,
                    "scenario": {**entry["scenario"], "id": f"{task_id}-C{n:03d}"},
                    "matches_official": match,
                }
            )
        out_tasks[task_id] = entries
    distinct = sum(len(v) for v in out_tasks.values())
    return {
        "note": (
            "Conditions variant C designed and simulated on PLCWorld dev tasks, for a "
            "reference-program check. Values are within the study's range rules."
        ),
        "counts": {
            "runs": sum(1 for r in records if r.variant == "C" and not is_infra(r)),
            "calls_that_ran": calls,
            "distinct_conditions": distinct,
            "tasks": len(out_tasks),
            "match_an_official_condition": overlap,
            "could_not_rebuild": len(rebuild_failures),
        },
        "could_not_rebuild": rebuild_failures,
        "tasks": out_tasks,
    }


def summary(batch: dict[str, Any]) -> str:
    c = batch["counts"]
    lines = [
        "# Variant C conditions for the reference check",
        "",
        f"- runs: {c['runs']}; simulate calls that ran: {c['calls_that_ran']}",
        f"- distinct conditions: {c['distinct_conditions']} over {c['tasks']} tasks",
        f"- matching an official condition exactly: {c['match_an_official_condition']}",
        f"- could not rebuild: {c['could_not_rebuild']}",
        "",
        "| task | distinct | match official | C's program failed it at least once |",
        "|---|---:|---:|---:|",
    ]
    for task_id, entries in batch["tasks"].items():
        matched = sum(e["matches_official"] is not None for e in entries)
        failed = sum("failed" in e["c_program_outcome"] for e in entries)
        lines.append(f"| {task_id} | {len(entries)} | {matched} | {failed} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out_dirs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    loaded = load(args.out_dirs)
    batch = build_batch(select_records(loaded.runs), SimConfig.from_env())
    args.out.write_text(json.dumps(batch, indent=1) + "\n", encoding="utf-8")
    text = summary(batch)
    if args.summary:
        args.summary.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
