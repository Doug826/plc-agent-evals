"""Prompt assembly from PUBLIC files only, versioned under agent/prompts/<version>/.

system = PLCWorld's shared system instructions
         + our answer-format note (prompts/<version>/output.md; output_c.md for C,
           which asks for tested_conditions instead of leaving it empty)
         + for variants B and C, the check_program note (prompts/<version>/variant_b.md)
         + for variant C, the simulate note (prompts/<version>/variant_c.md)
user   = the task's PLCWorld user prompt, unchanged

v3 carries the v2 texts of A and B over unchanged, so all three variants share one
version; only C's texts are new. v4 (10 Dec 2026 decision) changes only C's simulate
note: simulate results now include an I/O event summary. A and B texts are unchanged.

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
PROMPT_VERSION = "v4"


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
    output_note = "output_c.md" if variant == "C" else "output.md"
    parts = [task.system.strip(), _template(version, output_note)]
    if variant in ("B", "C"):
        parts.append(
            _template(version, "variant_b.md").format(
                max_repairs=caps.max_repairs, max_model_requests=caps.max_model_requests
            )
        )
    if variant == "C":
        parts.append(
            _template(version, "variant_c.md").format(
                max_simulate_calls=caps.max_simulate_calls,
                max_model_requests=caps.max_model_requests,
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
