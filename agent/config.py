"""Agent settings shared by variants B and C: caps and the price table (USD).

Every number marked TO BE FIXED BY DOUG is a placeholder chosen only so the code
runs. Nothing here picks a model: the model is always passed in as a config
string such as "openai:<model-id>" or "anthropic:<model-id>".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any, Literal

Variant = Literal["A", "B", "C"]
VARIANTS: tuple[Variant, ...] = ("A", "B", "C")


@dataclass(frozen=True)
class AgentCaps:
    """Hard limits on one agent run. Variant A always uses max_model_requests=1.

    max_model_requests: model requests per run (pydantic-ai UsageLimits.request_limit).
    max_repairs: check_program calls allowed after a check that found errors.
    max_output_tokens: per-request output cap sent to the provider (ModelSettings.max_tokens).
    max_total_tokens: tokens per run over all requests, or None for no run-level cap.
    max_simulate_calls: simulate calls per run (C only; B and A never use it). A call the
        guard rejects counts; a call on a task with no simulation does not. Every
        simulate call also happens inside a model request, so max_model_requests and
        max_total_tokens bound C exactly as they bound B.
    """

    max_model_requests: int
    max_repairs: int
    max_output_tokens: int
    max_total_tokens: int | None
    max_simulate_calls: int = 4  # TO BE FIXED BY DOUG (placeholder)

    def __post_init__(self) -> None:
        if (
            self.max_model_requests < 1
            or self.max_repairs < 0
            or self.max_output_tokens < 1
            or self.max_simulate_calls < 0
        ):
            raise ValueError("caps must be positive (max_repairs, max_simulate_calls may be 0)")
        if self.max_total_tokens is not None and self.max_total_tokens < 1:
            raise ValueError("max_total_tokens must be positive or None")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# TO BE FIXED BY DOUG: placeholder caps for B and C (C uses this same caps object).
# 32768 output tokens matches the default of PLCWorld's scripts/generate_once.py;
# the others are guesses.
# Shared caps for B and C (Doug, 12 Dec 2026). The 12 Dec B against C shakedown hit the
# old 4-request cap 4 times in C and never in B, so requests went from 4 to 6; the rest
# is unchanged from that run. B never uses max_simulate_calls.
DEFAULT_CAPS = AgentCaps(
    max_model_requests=6,
    max_repairs=2,
    max_output_tokens=32768,
    max_total_tokens=120_000,
    max_simulate_calls=4,
)


@dataclass(frozen=True)
class ModelPrice:
    """List price in USD (the providers' currency) per million tokens. None means not set.

    cached_input: price of a cache read. None bills cache reads at the input rate.
    cache_write: price of a cache write. None bills cache writes at the input rate.
    Reasoning/thinking tokens are part of output tokens and bill at the output rate.
    """

    input_per_mtok_usd: Decimal | None = None
    output_per_mtok_usd: Decimal | None = None
    cached_input_per_mtok_usd: Decimal | None = None
    cache_write_per_mtok_usd: Decimal | None = None


# Standard-tier list prices, USD per million tokens, checked by Doug on 11 Dec 2026.
# Keys are the exact model config strings passed with --model / --models.
# Anthropic cache read/write prices were not part of that check, so they stay None
# (billed at the input rate); runs record cache tokens so this can be seen.
PRICES_CHECKED = "2026-12-11"
PRICES: dict[str, ModelPrice] = {
    "anthropic:claude-haiku-5-5": ModelPrice(Decimal("0.10"), Decimal("0.50")),
    "anthropic:claude-sonnet-5-5": ModelPrice(Decimal("2"), Decimal("10")),
    "anthropic:claude-opus-5-5": ModelPrice(Decimal("4"), Decimal("20")),
    "openai:gpt-6.1-terra": ModelPrice(
        Decimal("1.00"), Decimal("5.00"), cached_input_per_mtok_usd=Decimal("0.05")
    ),
}

# APPROXIMATE, for reporting only: a fixed USD->GBP rate, not a live one. Costs are
# always recorded in USD; summaries show GBP = USD x this rate. Update by hand.
USD_TO_GBP_APPROX = Decimal("0.75")


@dataclass(frozen=True)
class TokenUsage:
    """Token counts for one run, using pydantic-ai's conventions.

    input_tokens includes cache reads and writes; output_tokens includes reasoning.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0


def cost_usd(
    model: str,
    usage: TokenUsage,
    usage_reported: bool,
    prices: dict[str, ModelPrice] | None = None,
) -> Decimal | None:
    """Cost of one run in USD from the price table, or None if usage or prices are missing."""
    price = (PRICES if prices is None else prices).get(model)
    if not usage_reported or price is None:
        return None
    if price.input_per_mtok_usd is None or price.output_per_mtok_usd is None:
        return None
    read_price = price.cached_input_per_mtok_usd or price.input_per_mtok_usd
    write_price = price.cache_write_per_mtok_usd or price.input_per_mtok_usd
    uncached = max(usage.input_tokens - usage.cache_read_tokens - usage.cache_write_tokens, 0)
    total = (
        Decimal(uncached) * price.input_per_mtok_usd
        + Decimal(usage.cache_read_tokens) * read_price
        + Decimal(usage.cache_write_tokens) * write_price
        + Decimal(usage.output_tokens) * price.output_per_mtok_usd
    )
    return total / Decimal(1_000_000)


def usd_to_gbp_approx(usd: Decimal | float) -> Decimal:
    return Decimal(str(usd)) * USD_TO_GBP_APPROX
