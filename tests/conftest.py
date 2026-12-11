"""Pytest hooks. Under REQUIRE_PLCWORLD=1 (set by `make ci`) any skip is a failure, and the
session fails unless integration tests actually ran and passed."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

_REQUIRED = os.environ.get("REQUIRE_PLCWORLD") == "1"


def pytest_sessionstart(session: pytest.Session) -> None:
    if not _REQUIRED:
        return
    d = os.environ.get("PLCWORLD_DIR")
    if not d or not (Path(d) / "evaluator" / "evaluate.py").is_file():
        pytest.exit(
            "REQUIRE_PLCWORLD=1 but PLCWORLD_DIR is unset or is not a PLCWorld clone",
            returncode=3,
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):  # type: ignore[no-untyped-def]
    outcome = yield
    rep = outcome.get_result()
    if _REQUIRED and rep.skipped:
        rep.outcome = "failed"
        rep.longrepr = f"REQUIRE_PLCWORLD=1: no test may skip ({rep.longrepr})"
    if rep.when == "call" and rep.passed and item.get_closest_marker("integration"):
        _passed_integration.append(item.nodeid)


_passed_integration: list[str] = []


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if _REQUIRED and exitstatus == 0 and not _passed_integration:
        session.exitstatus = 1
        print("\nREQUIRE_PLCWORLD=1: no integration test ran and passed")
