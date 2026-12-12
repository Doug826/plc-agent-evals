"""Fake pilot out-dirs (runs.jsonl and grades.jsonl) built from the models."""

from __future__ import annotations

import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

from agent.models import (
    CheckCall,
    ConditionGrade,
    FinalAnswer,
    GradeRecord,
    RunRecord,
    SimulateCall,
)

Cond = tuple[bool | None, bool | None, str | None]  # U, V, failure reason


def fake_run(
    variant: str,
    task: str,
    seed: int | None,
    *,
    status: Any = "ok",
    model: str = "p:m",
    cost: str | None = "0.10",
    duration: float = 10.0,
    has_final: bool = True,
    checks: list[CheckCall] | None = None,
    sims: list[SimulateCall] | None = None,
) -> RunRecord:
    sims = sims or []
    return RunRecord(
        run_id=uuid.uuid4().hex,
        created_utc="2026-12-12T00:00:00Z",
        git_commit=None,
        git_dirty=None,
        dataset_version="split-v1",
        plcworld_inputs_version="x",
        variant=variant,  # type: ignore[arg-type]
        task_id=task,
        model=model,
        model_ids=[],
        prompt_version="v1",
        prompt_hash="h" * 64,
        system_sha256="s",
        user_sha256="u",
        seed=seed,
        temperature=None,
        settings_warnings=[],
        caps={},
        status=status,
        turns=1,
        tool_calls=0,
        checks=checks or [],
        input_tokens=1,
        output_tokens=1,
        total_tokens=2,
        usage_reported=True,
        cost_usd=Decimal(cost) if cost is not None else None,
        duration_s=duration,
        final=FinalAnswer(program="PROGRAM Main\nEND_PROGRAM\n") if has_final else None,
        final_program_sha256="abc123" if has_final else None,
        final_from_last_check=False,
        final_matches_passing_check=None,
        simulate_calls=sum(s.counted for s in sims),
        simulate_rejected=sum(s.outcome == "rejected" for s in sims),
        simulate_log=sims,
    )


def fake_sim(outcome: Any, agent_outcome: str | None = None) -> SimulateCall:
    return SimulateCall(
        program_sha256="abc123",
        values={},
        outcome=outcome,
        counted=outcome in ("ran", "rejected"),
        agent_outcome=agent_outcome,
    )


def fake_grade(run: RunRecord, conds: list[Cond]) -> GradeRecord:
    return GradeRecord(
        run_id=run.run_id,
        task_id=run.task_id,
        variant=run.variant,
        model=run.model,
        seed=run.seed,
        prompt_hash=run.prompt_hash,
        dataset_version=run.dataset_version,
        final_program_sha256=run.final_program_sha256,
        plcworld_commit=None,
        git_commit=None,
        graded_utc="2026-12-12T00:00:00Z",
        conditions=[
            ConditionGrade(
                official_index=i,
                status="ok" if u is not None else "infra_error",
                U=u,
                V=v,
                failure_reason=reason,
                duration_s=1.0,
            )
            for i, (u, v, reason) in enumerate(conds)
        ],
    )


def write_outdir(path: Path, items: list[tuple[RunRecord, list[Cond] | None]]) -> Path:
    """Write runs.jsonl and grades.jsonl; a None condition list means ungraded."""
    path.mkdir(parents=True, exist_ok=True)
    with (path / "runs.jsonl").open("w", encoding="utf-8") as runs:
        with (path / "grades.jsonl").open("w", encoding="utf-8") as grades:
            for run, conds in items:
                runs.write(run.model_dump_json() + "\n")
                if conds is not None:
                    grades.write(fake_grade(run, conds).model_dump_json() + "\n")
    return path
