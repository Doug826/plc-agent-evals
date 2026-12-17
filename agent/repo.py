"""Repo facts for run records, and the test-split lock (CLAUDE.md rule 2)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = REPO_ROOT / "tasks" / "split-v2.json"
# Parts locked like test (CLAUDE.md rule 2, docs/split-v2-rule.md part d).
LOCKED_PARTS = ("test", "quarantine")
ANALYSIS_PLAN = REPO_ROOT / "docs" / "analysis-plan.md"


class TaskNotAllowed(Exception):
    pass


def read_split(path: Path = SPLIT_FILE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_version(path: Path = SPLIT_FILE) -> str:
    return str(read_split(path)["dataset_version"])


def check_task_allowed(
    task_id: str,
    allow_test: bool,
    split_path: Path = SPLIT_FILE,
    analysis_plan: Path = ANALYSIS_PLAN,
) -> str:
    """Return the task's split ("dev", "test" or "quarantine"), or raise TaskNotAllowed.

    Test and quarantine tasks are locked alike: they need allow_test AND a
    docs/analysis-plan.md. Unknown tasks are refused.
    """
    split = read_split(split_path)
    if task_id in split["dev"]:
        return "dev"
    for part in LOCKED_PARTS:
        if task_id in split.get(part, []):
            if not allow_test:
                raise TaskNotAllowed(
                    f"{task_id} is a {part}-split task; the {part} split is locked"
                )
            if not analysis_plan.is_file():
                raise TaskNotAllowed(
                    f"{task_id} is a {part}-split task and docs/analysis-plan.md does not exist"
                )
            return part
    raise TaskNotAllowed(f"{task_id} is not in {split_path.name}")


def locked_tasks(split: dict[str, Any]) -> set[str]:
    """Every task locked like test: the test and quarantine parts."""
    return {t for part in LOCKED_PARTS for t in split.get(part, [])}


def _git(*args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def git_commit() -> str | None:
    out = _git("rev-parse", "HEAD")
    return out.strip() if out else None


def git_dirty() -> bool | None:
    out = _git("status", "--porcelain", "--untracked-files=no")
    return None if out is None else bool(out.strip())
