"""CLI: run one agent variant on one task and append the run record.

    uv run python -m agent.run --variant B --task MAT-E01 --model openai:<model-id> --seed 1
    uv run python -m agent.run --variant C --task MAT-E01 --model openai:<model-id> --seed 1

Variant C also simulates conditions it designs inside the task's published ranges,
through PLCWorld (PLCWORLD_DIR). On a task with no usable ranges it still runs, and
every simulate call gets "not available" (recorded as simulation_available=False).

The model is required and has no default. API keys come from the environment
(e.g. OPENAI_API_KEY, ANTHROPIC_API_KEY via a git-ignored .env); they are never
written anywhere. Test and quarantine tasks are refused unless --allow-test is given AND
docs/analysis-plan.md exists (CLAUDE.md rule 2). Grading the final program on the
official conditions is a separate step: python -m evals.grade_run.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic_ai.messages import ModelMessagesTypeAdapter

from agent.config import DEFAULT_CAPS, VARIANTS
from agent.effort import EFFORTS
from agent.models import RunRecord
from agent.repo import REPO_ROOT, TaskNotAllowed, check_task_allowed

DEFAULT_OUT = REPO_ROOT / "results" / "runs" / "agent-runs.jsonl"
DEFAULT_TRANSCRIPTS = REPO_ROOT / "results" / "transcripts"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m agent.run", description=__doc__)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--task", required=True, help="PLCWorld task ID, e.g. MAT-E01")
    parser.add_argument(
        "--model", required=True, help='pydantic-ai model string, e.g. "openai:<model-id>"'
    )
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--effort", choices=EFFORTS, default=None, help="reasoning effort; omit to not send one"
    )
    parser.add_argument("--temperature", type=float, default=None, help="omit to not send one")
    parser.add_argument("--allow-test", action="store_true", help="needs docs/analysis-plan.md")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="JSONL file to append to")
    parser.add_argument("--transcripts", type=Path, default=DEFAULT_TRANSCRIPTS)
    return parser.parse_args(argv)


def append_record(record: RunRecord, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        split = check_task_allowed(args.task, args.allow_test)
    except TaskNotAllowed as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2
    if split in ("test", "quarantine"):
        print(
            f"{split.capitalize()}-split run: append it to TEST_LOG.md (CLAUDE.md rule 2).",
            file=sys.stderr,
        )

    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    from agent.core import run_agent  # imported late so a refusal touches nothing
    from agent.telemetry import configure_logfire

    configure_logfire()
    record, messages = run_agent(
        args.variant,
        args.task,
        args.model,
        seed=args.seed,
        temperature=args.temperature,
        effort=args.effort,
        caps=DEFAULT_CAPS,
    )
    append_record(record, args.out)
    args.transcripts.mkdir(parents=True, exist_ok=True)
    (args.transcripts / f"{record.run_id}.json").write_bytes(
        ModelMessagesTypeAdapter.dump_json(messages, indent=2)
    )
    print(
        f"{record.run_id} {record.variant} {record.task_id} status={record.status} "
        f"turns={record.turns} repairs={record.repairs} tokens={record.total_tokens} "
        f"cost_usd={record.cost_usd}"
        + (
            f" simulate={record.simulate_calls} rejected={record.simulate_rejected} "
            f"unavailable={record.simulate_unavailable} "
            f"tested_conditions_match={record.tested_conditions_match}"
            if record.variant == "C"
            else ""
        )
    )
    return 0 if record.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
