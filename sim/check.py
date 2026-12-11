"""sim.check(): PLCWorld's submission-profile gate on a program, without running the plant.

This is the only PLCWorld check the agent may use (through its check_program
tool). It runs the gate script and contract file that the task's own backend runs
in its "submission_profile" phase: it parses the ST with PLCWorld's parser and
strict type profile, then applies the execution contract (one PROGRAM Main, every
listed I/O with its exact type, read-only inputs, supported FB types and
functions, no unlisted X/Y/D addresses). No plant is built and no condition or
scenario file is read, so the result says nothing about plant behaviour.

What comes back is reduced to issue kind, line, I/O or variable name and the
parser's message. Nothing else from PLCWorld is passed on.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

from sim.config import SimConfig
from sim.executor import ExecOutcome, Executor, make_executor
from sim.wrapper import sha256_text

MAX_MESSAGE_CHARS = 300
MAX_ISSUES = 50


class CheckUnavailable(Exception):
    """The gate could not run (PLCWorld or node missing, runner crash).

    Not the program's fault: do not show the message to the agent and do not
    count the call against its repair cap.
    """


class CheckIssue(BaseModel):
    """One compile or contract error. line is None when the gate gives no line."""

    model_config = ConfigDict(frozen=True)

    kind: str
    line: int | None = None
    name: str | None = None
    message: str | None = None


class CheckResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    program_sha256: str
    ok: bool
    issues: list[CheckIssue]


def _line(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _text(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value)[:MAX_MESSAGE_CHARS]


def _strict_profile_issues(message: str) -> list[CheckIssue] | None:
    """The parser reports strict-profile problems as a JSON list inside its message."""
    try:
        items = json.loads(message)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(items, list) or not all(isinstance(i, Mapping) for i in items):
        return None
    return [
        CheckIssue(
            kind=str(i.get("kind") or "profile_error"),
            line=_line(i.get("line")),
            message=_text(i.get("detail")),
        )
        for i in items
    ]


def parse_profile(profile: Mapping[str, Any]) -> tuple[bool, list[CheckIssue]]:
    """Turn the gate's {"ok", "errors"} into (ok, issues). Raises ValueError if malformed."""
    ok = profile.get("ok")
    errors = profile.get("errors")
    if not isinstance(ok, bool) or not isinstance(errors, list):
        raise ValueError("gate output has no ok/errors")
    issues: list[CheckIssue] = []
    for err in errors:
        if not isinstance(err, Mapping):
            raise ValueError("gate error entry is not an object")
        kind = str(err.get("kind") or "error")
        message = err.get("message")
        if kind == "local_parse_error" and isinstance(message, str):
            nested = _strict_profile_issues(message)
            if nested:
                issues.extend(nested)
                continue
        issues.append(
            CheckIssue(
                kind=kind,
                line=_line(err.get("line")),
                name=_text(err.get("name")),
                message=_text(message),
            )
        )
    if not ok and not issues:
        issues.append(CheckIssue(kind="error"))
    return ok, issues[:MAX_ISSUES]


def check(
    task_id: str,
    program: str,
    *,
    config: SimConfig | None = None,
    executor: Executor | None = None,
) -> CheckResult:
    """Run the task's submission-profile gate on `program`. Raises CheckUnavailable."""
    config = config or SimConfig.from_env()
    execute = executor or make_executor(config)
    request: dict[str, Any] = {"op": "check", "task_id": task_id, "program": program}
    attempts = 0
    outcome = ExecOutcome()
    while True:
        attempts += 1
        outcome = execute(request, config.timeout_s)
        if outcome.result is not None or not outcome.transient or attempts > config.max_retries:
            break
    if outcome.result is None:
        raise CheckUnavailable(outcome.infra_reason or "unknown")
    try:
        ok, issues = parse_profile(outcome.result)
    except ValueError as exc:
        raise CheckUnavailable(f"unexpected gate output: {exc}") from exc
    return CheckResult(task_id=task_id, program_sha256=sha256_text(program), ok=ok, issues=issues)
