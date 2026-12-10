"""Logfire instrumentation, off unless LOGFIRE_TOKEN is set in the environment.

Logfire reads the token from the environment itself; this module never reads,
stores or logs it, and API keys never pass through here.
"""

from __future__ import annotations

import os


def configure_logfire() -> bool:
    """Turn on Logfire for pydantic-ai if LOGFIRE_TOKEN is set. Returns whether it is on."""
    if not os.environ.get("LOGFIRE_TOKEN"):
        return False
    import logfire

    logfire.configure(
        service_name="plc-agent-evals",
        send_to_logfire="if-token-present",
        console=False,
    )
    logfire.instrument_pydantic_ai()
    return True
