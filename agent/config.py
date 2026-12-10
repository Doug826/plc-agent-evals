"""Agent settings shared by variants B and C: caps and the price table.

Every number marked TO BE FIXED BY DOUG is a placeholder chosen only so the code
runs. Nothing here picks a model: the model is always passed in as a config
string such as "openai:<model-id>" or "anthropic:<model-id>".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any, Literal

Variant = Literal["A", "B"]
VARIANTS: tuple[Variant, ...] = ("A", "B")


@dataclass(frozen=True)
class AgentCaps:
    """Hard limits on one agent run. Variant A always uses max_model_requests=1.

    max_model_requests: model requests per run (pydantic-ai UsageLimits.request_limit).
    max_repairs: check_program calls allowed after a check that found errors.
    max_output_tokens: per-request output cap sent to the provider (ModelSettings.max_tokens).
    max_total_tokens: tokens per run over all requests, or None for no run-level cap.
    """

    max_model_requests: int
    max_repairs: int
    max_output_tokens: int
    max_total_tokens: int | None

    def __post_init__(self) -> None:
        if self.max_model_requests < 1 or self.max_repairs < 0 or self.max_output_tokens < 1:
            raise ValueError("caps must be positive (max_repairs may be 0)")
        if self.max_total_tokens is not None and self.max_total_tokens < 1:
            raise ValueError("max_total_tokens must be positive or None")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# TO BE FIXED BY DOUG: placeholder caps for B (and later C). 32768 output tokens
# matches the default of PLCWorld's scripts/generate_once.py; the others are guesses.
DEFAULT_CAPS = AgentCaps(
    max_model_requests=8,  # TO BE FIXED BY DOUG
    max_repairs=3,  # TO BE FIXED BY DOUG
    max_output_tokens=32768,  # TO BE FIXED BY DOUG
    max_total_tokens=None,  # TO BE FIXED BY DOUG
)


@dataclass(frozen=True)
class ModelPrice:
    """Price in GBP per million tokens. None means not set: no cost is computed."""

    input_per_mtok_gbp: Decimal | None = None
    output_per_mtok_gbp: Decimal | None = None


# TO BE FIXED BY DOUG: keys are the exact model config strings passed with --model.
# These are placeholders, NOT real prices. With None, run records get cost_gbp=None.
PRICES: dict[str, ModelPrice] = {
    "openai:MODEL-ID-TO-BE-FIXED-BY-DOUG": ModelPrice(),
    "anthropic:MODEL-ID-TO-BE-FIXED-BY-DOUG": ModelPrice(),
}


def cost_gbp(
    model: str,
    input_tokens: int,
    output_tokens: int,
    usage_reported: bool,
    prices: dict[str, ModelPrice] | None = None,
) -> Decimal | None:
    """Cost of one run from the price table, or None if usage or prices are missing."""
    price = (PRICES if prices is None else prices).get(model)
    if not usage_reported or price is None:
        return None
    if price.input_per_mtok_gbp is None or price.output_per_mtok_gbp is None:
        return None
    million = Decimal(1_000_000)
    return (
        Decimal(input_tokens) * price.input_per_mtok_gbp
        + Decimal(output_tokens) * price.output_per_mtok_gbp
    ) / million
