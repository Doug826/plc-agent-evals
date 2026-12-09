"""Settings for running PLCWorld: where it is, how to execute it, timeouts and retries."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]

Mode = Literal["native", "docker"]


@dataclass(frozen=True)
class SimConfig:
    """How sim.run() executes PLCWorld.

    Read from the environment by `from_env()`:

    - PLCWORLD_DIR: the PLCWorld clone (default ../PLCWorld next to this repo)
    - PLC_SIM_MODE: "native" (default) or "docker"
    - PLC_SIM_TIMEOUT_S: per-attempt process timeout in seconds (default 300)
    - PLC_SIM_MAX_RETRIES: retries after a transient infrastructure error (default 2)
    - PLC_SIM_PYTHON: interpreter for native mode (default python3)
    - PLCWORLD_COMMIT: overrides `git rev-parse HEAD` in PLCWORLD_DIR
    """

    plcworld_dir: Path
    mode: Mode = "native"
    timeout_s: float = 300.0
    max_retries: int = 2
    python: str = "python3"
    docker_service: str = "evaluator"
    plcworld_commit: str | None = None

    @classmethod
    def from_env(cls) -> SimConfig:
        env = os.environ
        mode = env.get("PLC_SIM_MODE", "native")
        if mode not in ("native", "docker"):
            raise ValueError(f"PLC_SIM_MODE must be native or docker, not {mode!r}")
        default_dir = REPO_ROOT.parent / "PLCWorld"
        return cls(
            plcworld_dir=Path(env.get("PLCWORLD_DIR") or default_dir).resolve(),
            mode=mode,
            timeout_s=float(env.get("PLC_SIM_TIMEOUT_S", "300")),
            max_retries=int(env.get("PLC_SIM_MAX_RETRIES", "2")),
            python=env.get("PLC_SIM_PYTHON", "python3"),
            plcworld_commit=env.get("PLCWORLD_COMMIT") or None,
        )
