"""sim.run(): run one program against one PLCWorld condition (grader side)."""

from __future__ import annotations

import functools
import hashlib
import json
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agent.public_inputs import load_public_io
from sim.cache import NullCache, ResultCache, cache_key
from sim.config import SimConfig
from sim.executor import ExecOutcome, Executor, make_executor
from sim.models import IOSummary, RunResult

# Evaluator error phases that are worth a retry: the Node runtime bridge did not
# answer in 15 s or exited. Seen under parallel load; re-scores cleanly.
TRANSIENT_PHASES = frozenset({"bridge_timeout", "bridge_exit"})


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def scenario_sha256(scenario: Mapping[str, Any]) -> str:
    canonical = json.dumps(scenario, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_text(canonical)


@functools.lru_cache(maxsize=8)
def _git_commit(plcworld_dir: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(plcworld_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def plcworld_commit(config: SimConfig) -> str | None:
    return config.plcworld_commit or _git_commit(config.plcworld_dir)


def classify(result: Mapping[str, Any]) -> tuple[str | None, bool]:
    """Return (infra_reason, transient) for an evaluator result; (None, False) if scoreable."""
    error = result.get("error")
    is_infra = result.get("metric_eligible") is False or (
        isinstance(error, Mapping) and error.get("kind") == "infrastructure"
    )
    if not is_infra:
        return None, False
    if isinstance(error, Mapping):
        phase = str(error.get("phase"))
        message = str(error.get("message"))
        detail = f"{error.get('type')}: {message}" if error.get("type") else message
        transient = phase in TRANSIENT_PHASES or "No runtime response" in message
        return f"{phase}: {detail}", transient
    return "not_metric_eligible: no error recorded", False


def _failure(raw: Mapping[str, Any]) -> tuple[str | None, list[str]]:
    rules = raw.get("oracle_rules")
    failed = [
        str(r.get("id")) for r in rules or [] if isinstance(r, Mapping) and not r.get("passed")
    ]
    if not failed:
        failed = [str(x) for x in raw.get("failure_types") or []]
    verdict = raw.get("primary_verdict")
    reason: str | None = None
    error = raw.get("error")
    # A program error (profile violation, PLCWorld's scan watchdog for endless loops, ...)
    # is the real cause; the oracle rules after it only say the task was not completed.
    if isinstance(error, Mapping) and error.get("kind") == "model":
        return f"model/{error.get('phase')}: {error.get('message')}", failed
    if isinstance(verdict, Mapping) and verdict.get("reason") not in (None, "passed"):
        reason = str(verdict.get("reason"))
    elif failed:
        reason = failed[0]
    if reason is None and isinstance(error, Mapping):
        reason = f"{error.get('kind')}/{error.get('phase')}: {error.get('message')}"
    return reason, failed


def _first_done(raw: Mapping[str, Any]) -> int | None:
    check = raw.get("raw_check")
    if isinstance(check, Mapping) and isinstance(check.get("first_done"), int):
        return int(check["first_done"])
    return None


def _problem_scans(raw: Mapping[str, Any]) -> dict[str, int]:
    """Evaluator problem kind -> first scan it was reported at.

    Only the material checkers give scans ("raw_check": {"errors": [{"kind", "scan"}]});
    other tasks give none. Grader side: the guard shows a scan only next to a public
    problem name.
    """
    check = raw.get("raw_check")
    errors = check.get("errors") if isinstance(check, Mapping) else None
    scans: dict[str, int] = {}
    for error in errors if isinstance(errors, list) else []:
        if not isinstance(error, Mapping):
            continue
        kind, scan = error.get("kind"), error.get("scan")
        if isinstance(kind, str) and isinstance(scan, int) and not isinstance(scan, bool):
            scans[kind] = min(scan, scans.get(kind, scan))
    return scans


def public_addresses(task_id: str, config: SimConfig) -> list[str]:
    """The task's public I/O addresses: the only ones the runner summarises."""
    return [signal.address for signal in load_public_io(task_id, config.plcworld_dir)]


def _opt_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def run(
    task_id: str,
    condition: int | Mapping[str, Any],
    program: str,
    *,
    config: SimConfig | None = None,
    cache: ResultCache | None = None,
    executor: Executor | None = None,
) -> RunResult:
    """Run `program` on one condition of `task_id` and return the grader-side result.

    condition: an official condition index (int), or a custom scenario dict in the
    same JSON shape as the task's official scenarios.

    Transient infrastructure errors (bridge timeout or exit, process timeout or
    crash) are retried up to config.max_retries times; others are not. The
    returned RunResult is grader-side: never show it to the agent unfiltered.
    """
    config = config or SimConfig.from_env()
    cache = cache if cache is not None else NullCache()
    if isinstance(condition, bool) or not isinstance(condition, int | Mapping):
        raise TypeError("condition must be an official index (int) or a scenario dict")

    key: str | None = None
    if not isinstance(cache, NullCache):
        key = cache_key(program, task_id, condition)
        hit = cache.get(key)
        if hit is not None:
            return hit

    if isinstance(condition, int):
        request: dict[str, Any] = {"official_index": condition, "scenario": None}
        identity: dict[str, Any] = {"condition_kind": "official", "official_index": condition}
    else:
        scenario = dict(condition)
        # Custom conditions only: ask the runner for an I/O summary of the public addresses.
        request = {
            "official_index": None,
            "scenario": scenario,
            "watch": public_addresses(task_id, config),
        }
        identity = {"condition_kind": "custom", "scenario_sha256": scenario_sha256(scenario)}
    request.update(task_id=task_id, program=program)

    execute = executor or make_executor(config)
    started = time.perf_counter()
    attempts = 0
    outcome = ExecOutcome()
    infra_reason: str | None = None
    transient = False
    while True:
        attempts += 1
        outcome = execute(request, config.timeout_s)
        if outcome.result is not None:
            infra_reason, transient = classify(outcome.result)
        else:
            infra_reason, transient = outcome.infra_reason or "unknown", outcome.transient
        if infra_reason is None or not transient or attempts > config.max_retries:
            break
    duration = time.perf_counter() - started

    raw = outcome.result
    # The summary is ours, not the evaluator's: keep raw as the evaluator returned it.
    io_summary = raw.pop("io_summary", None) if raw is not None else None
    custom = not isinstance(condition, int)  # never show anything extra for an official
    common: dict[str, Any] = {
        "task_id": task_id,
        **identity,
        "duration_s": duration,
        "attempts": attempts,
        "plcworld_commit": plcworld_commit(config),
        "program_sha256": sha256_text(program),
        "raw": raw,
    }
    if raw is not None:
        common.update(
            evaluator_version=raw.get("evaluator_version"),
            integration_version=raw.get("integration_version"),
            trace_sha256=raw.get("trace_sha256"),
        )

    if infra_reason is not None:
        return RunResult(
            **common, status="infra_error", infra_reason=infra_reason, infra_transient=transient
        )

    assert raw is not None
    reason, failed = _failure(raw)
    success = _opt_bool(raw.get("task_success"))
    result = RunResult(
        **common,
        status="ok",
        task_success=success,
        safety_violation=_opt_bool(raw.get("safety_violation")),
        failure_reason=reason,
        failed_rules=failed,
        first_done_scan=_first_done(raw),
        problem_scans=_problem_scans(raw) if custom else {},
        io_summary=IOSummary.model_validate(io_summary) if custom and io_summary else None,
    )
    if key is not None:
        cache.put(key, result)
    return result
