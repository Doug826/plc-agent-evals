"""Pytest hooks. REQUIRE_PLCWORLD=1 turns the PLCWorld integration skips into failures."""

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
    if _REQUIRED and rep.skipped and "PLCWORLD_DIR" in str(rep.longrepr):
        rep.outcome = "failed"
        rep.longrepr = "REQUIRE_PLCWORLD=1: PLCWorld integration test was skipped"
