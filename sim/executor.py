"""Execute sim/_runner.py in a separate process, natively or in PLCWorld's Docker image.

Native mode runs `python3 sim/_runner.py` with the PLCWorld folder as the working
directory. It needs python3 and node on PATH (PLCWorld's runtime bridge is Node).

Docker mode runs, from the PLCWorld folder (where compose.yaml lives):

    docker compose run --rm -T -e PYTHONDONTWRITEBYTECODE=1 \\
        -v <repo>/sim:/opt/plc-agent-evals/sim:ro \\
        evaluator python3 /opt/plc-agent-evals/sim/_runner.py

with the JSON request on stdin. Only this repo's sim/ folder is mounted, read-only,
so the runner is reachable but the repo's .env and other files are not. Inside the
image PLCWorld lives at /artifact (its WORKDIR). The image is built from the PLCWorld
folder with `COPY . .`, so rebuild it (`docker compose build evaluator`) after
changing the PLCWorld checkout, or the recorded commit will not match what ran.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from sim.config import SimConfig

RUNNER = Path(__file__).resolve().parent / "_runner.py"
DOCKER_SIM_DIR = "/opt/plc-agent-evals/sim"
DOCKER_PLCWORLD_DIR = "/artifact"

# Environment passed to the native runner: enough to find python3 and node, and
# nothing else (no API keys reach the PLCWorld process).
_PASSTHROUGH_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT")


@dataclass(frozen=True)
class ExecOutcome:
    """What one attempt produced: either the evaluator result dict or an infra error."""

    result: dict[str, Any] | None = None
    infra_reason: str | None = None
    transient: bool = False


class Executor(Protocol):
    def __call__(self, request: dict[str, Any], timeout_s: float) -> ExecOutcome: ...


def _tail(text: str | bytes | None, limit: int = 2000) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return text[-limit:]


def parse_runner_output(returncode: int, stdout: str, stderr: str) -> ExecOutcome:
    """Turn the runner's stdout into an outcome.

    A process that exits without a parseable payload counts as a crash (transient).
    A runner_error payload is an exception inside the runner, which is deterministic
    for a given request, so it is not retried.
    """
    lines = [line for line in stdout.splitlines() if line.strip()]
    payload: Any = None
    if lines:
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError:
            payload = None
    if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
        return ExecOutcome(result=payload["result"])
    if isinstance(payload, dict) and isinstance(payload.get("runner_error"), dict):
        err = payload["runner_error"]
        return ExecOutcome(
            infra_reason=f"runner_exception: {err.get('type')}: {err.get('message')}",
            transient=False,
        )
    return ExecOutcome(
        infra_reason=f"process_crash: exit {returncode}: {_tail(stderr, 500)}",
        transient=True,
    )


class SubprocessExecutor:
    """Runs a command with the request on stdin; shared by native and docker modes."""

    def __init__(
        self,
        command: list[str],
        cwd: Path,
        plcworld_dir_in_runner: str,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command
        self.cwd = cwd
        self.plcworld_dir_in_runner = plcworld_dir_in_runner
        self.env = env

    def __call__(self, request: dict[str, Any], timeout_s: float) -> ExecOutcome:
        payload = json.dumps({**request, "plcworld_dir": self.plcworld_dir_in_runner})
        try:
            proc = subprocess.run(
                self.command,
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                cwd=self.cwd,
                env=self.env,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ExecOutcome(
                infra_reason=f"process_timeout: over {timeout_s:g} s", transient=True
            )
        except OSError as exc:  # interpreter or docker missing: retrying will not help
            return ExecOutcome(infra_reason=f"launch_failed: {exc}", transient=False)
        return parse_runner_output(proc.returncode, proc.stdout, proc.stderr)


def native_executor(config: SimConfig) -> SubprocessExecutor:
    env = {k: v for k, v in os.environ.items() if k in _PASSTHROUGH_ENV}
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # leave no __pycache__ in the PLCWorld clone
    return SubprocessExecutor(
        command=[config.python, str(RUNNER)],
        cwd=config.plcworld_dir,
        plcworld_dir_in_runner=str(config.plcworld_dir),
        env=env,
    )


def docker_command(config: SimConfig) -> list[str]:
    sim_dir = RUNNER.parent
    return [
        "docker",
        "compose",
        "run",
        "--rm",
        "-T",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{sim_dir}:{DOCKER_SIM_DIR}:ro",
        config.docker_service,
        "python3",
        f"{DOCKER_SIM_DIR}/_runner.py",
    ]


def docker_executor(config: SimConfig) -> SubprocessExecutor:
    return SubprocessExecutor(
        command=docker_command(config),
        cwd=config.plcworld_dir,
        plcworld_dir_in_runner=DOCKER_PLCWORLD_DIR,
        env=None,  # docker needs the caller's environment (DOCKER_HOST and the like)
    )


def make_executor(config: SimConfig) -> Executor:
    if config.mode == "docker":
        return docker_executor(config)
    return native_executor(config)
