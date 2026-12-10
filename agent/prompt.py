"""Prompt assembly from PUBLIC files only, versioned under agent/prompts/<version>/.

system = PLCWorld's shared system instructions
         + our answer-format note (prompts/<version>/output.md)
         + for variant B, the check_program note (prompts/<version>/variant_b.md)
user   = the task's PLCWorld user prompt, unchanged

The prompt hash covers the version, variant, both messages, the output schema and
the tool descriptions, so any change the model could see changes the hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.config import AgentCaps, Variant
from agent.public_inputs import PublicTask

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
PROMPT_VERSION = "v1"


@dataclass(frozen=True)
class AssembledPrompt:
    version: str
    variant: Variant
    system: str
    user: str
    prompt_hash: str
    system_sha256: str  # PLCWorld's system instructions as published
    user_sha256: str  # PLCWorld's task prompt as published


def _template(version: str, name: str) -> str:
    return (PROMPTS_DIR / version / name).read_text(encoding="utf-8").strip()


def prompt_hash(
    version: str,
    variant: Variant,
    system: str,
    user: str,
    output_schema: dict[str, Any],
    tool_descriptions: dict[str, str],
) -> str:
    canonical = json.dumps(
        {
            "version": version,
            "variant": variant,
            "system": system,
            "user": user,
            "output_schema": output_schema,
            "tools": tool_descriptions,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def assemble(
    task: PublicTask,
    variant: Variant,
    caps: AgentCaps,
    output_schema: dict[str, Any],
    tool_descriptions: dict[str, str],
    version: str = PROMPT_VERSION,
) -> AssembledPrompt:
    parts = [task.system.strip(), _template(version, "output.md")]
    if variant == "B":
        parts.append(
            _template(version, "variant_b.md").format(
                max_repairs=caps.max_repairs, max_model_requests=caps.max_model_requests
            )
        )
    system = "\n\n".join(parts) + "\n"
    user = task.user
    return AssembledPrompt(
        version=version,
        variant=variant,
        system=system,
        user=user,
        prompt_hash=prompt_hash(version, variant, system, user, output_schema, tool_descriptions),
        system_sha256=task.system_sha256,
        user_sha256=task.user_sha256,
    )
