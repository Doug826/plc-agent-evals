"""sim.check(): the plant-free submission-profile gate.

Unit tests use a fake executor. Integration tests run PLCWorld's real gate and are
skipped unless PLCWORLD_DIR points at a clone.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from sim.check import CheckUnavailable, check, parse_profile
from sim.config import SimConfig
from sim.executor import ExecOutcome

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CONFIG = SimConfig(plcworld_dir=Path("/nonexistent/PLCWorld"), max_retries=1)
_DIR = os.environ.get("PLCWORLD_DIR")
PLCWORLD = Path(_DIR).resolve() if _DIR else None
needs_plcworld = pytest.mark.skipif(
    PLCWORLD is None or not (PLCWORLD / "evaluator" / "evaluate.py").is_file(),
    reason="PLCWORLD_DIR is not set or does not hold a PLCWorld clone",
)


class FakeExecutor:
    def __init__(self, *outcomes: ExecOutcome) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: dict[str, Any], timeout_s: float) -> ExecOutcome:
        self.requests.append(request)
        return self.outcomes.pop(0)


def test_parse_profile_ok() -> None:
    assert parse_profile({"ok": True, "errors": []}) == (True, [])


def test_parse_profile_splits_strict_profile_messages() -> None:
    nested = [{"kind": "undeclared_variable", "line": 17, "detail": "Y20"}]
    ok, issues = parse_profile(
        {"ok": False, "errors": [{"kind": "local_parse_error", "message": json.dumps(nested)}]}
    )
    assert not ok
    assert [(i.kind, i.line, i.message) for i in issues] == [("undeclared_variable", 17, "Y20")]


def test_parse_profile_keeps_only_whitelisted_fields() -> None:
    ok, issues = parse_profile(
        {
            "ok": False,
            "errors": [
                {"kind": "missing_IO", "name": "X10", "line": 0, "verdict": "secret"},
                {"kind": "local_parse_error", "message": "';' expected", "line": 4},
            ],
        }
    )
    assert not ok
    assert issues[0].model_dump() == {
        "kind": "missing_IO",
        "line": None,
        "name": "X10",
        "message": None,
    }
    assert issues[1].line == 4 and issues[1].message == "';' expected"


def test_parse_profile_rejects_malformed() -> None:
    with pytest.raises(ValueError):
        parse_profile({"task_success": True})


def test_check_sends_check_op_without_condition() -> None:
    fake = FakeExecutor(ExecOutcome(result={"ok": True, "errors": []}))
    result = check("MAT-E01", "PROGRAM Main END_PROGRAM", config=CONFIG, executor=fake)
    assert result.ok and result.issues == []
    (request,) = fake.requests
    assert request == {"op": "check", "task_id": "MAT-E01", "program": "PROGRAM Main END_PROGRAM"}


def test_check_retries_transient_then_raises() -> None:
    fake = FakeExecutor(
        ExecOutcome(infra_reason="process_crash", transient=True),
        ExecOutcome(infra_reason="process_crash", transient=True),
    )
    with pytest.raises(CheckUnavailable):
        check("MAT-E01", "x", config=CONFIG, executor=fake)
    assert len(fake.requests) == 2


def test_check_malformed_output_is_unavailable() -> None:
    fake = FakeExecutor(ExecOutcome(result={"task_success": False}))
    with pytest.raises(CheckUnavailable):
        check("MAT-E01", "x", config=CONFIG, executor=fake)


@pytest.mark.integration
@needs_plcworld
def test_real_gate_accepts_fixture() -> None:
    program = (FIXTURES / "mat_e01_program.st").read_text()
    result = check("MAT-E01", program)
    assert result.ok, result.issues


@pytest.mark.integration
@needs_plcworld
def test_real_gate_reports_line_for_broken_program() -> None:
    program = (FIXTURES / "mat_e01_program.st").read_text().replace("    D10 : INT;\n", "", 1)
    program = program.replace("    X10 : BOOL;", "    X10 : BOOL", 1)
    result = check("MAT-E01", program)
    assert not result.ok
    assert any(i.line is not None and i.line > 0 for i in result.issues)


@pytest.mark.integration
@needs_plcworld
def test_real_gate_type_error_has_line() -> None:
    program = (FIXTURES / "mat_e01_program.st").read_text()
    program = program.replace("Y2 := done;", "Y2 := 5;")
    result = check("MAT-E01", program)
    assert not result.ok
    lines = program.splitlines()
    flagged = [i.line for i in result.issues if i.line]
    assert flagged and "Y2 := 5;" in lines[flagged[0] - 1]


@pytest.mark.integration
@needs_plcworld
@pytest.mark.parametrize("task_id", ["MAT-H07", "MOT-M06"])
def test_real_gate_other_backends_run(task_id: str) -> None:
    program = (FIXTURES / "mat_e01_program.st").read_text()
    result = check(task_id, program)  # wrong I/O for these tasks: contract errors
    assert not result.ok
    assert any(i.kind == "missing_IO" for i in result.issues)
