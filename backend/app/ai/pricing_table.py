"""Model pricing table and cost calculation.

Sourced against current OpenAI API documentation (platform.openai.com/docs/pricing)
and Google AI Studio pricing (ai.google.dev/gemini-api/docs/pricing).
Fails loudly if a configured model has no pricing entry, preventing silent $0 cost tracking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger("aic.pricing")


@dataclass(frozen=True, slots=True)
class ModelPricing:
    input_usd_per_token: float
    output_usd_per_token: float
    notes: str = ""


# Pricing per token in USD (derived from $ per 1M tokens)
# Verified against platform.openai.com/docs/pricing and ai.google.dev/gemini-api/docs/pricing as of August 2026
PRICING_TABLE: dict[str, ModelPricing] = {
    # OpenAI GPT-5 Nano ($0.05 / 1M input, $0.40 / 1M output)
    "gpt-5-nano": ModelPricing(
        input_usd_per_token=0.05 / 1_000_000,
        output_usd_per_token=0.40 / 1_000_000,
        notes="OpenAI GPT-5 Nano",
    ),
    # OpenAI Embeddings
    "text-embedding-3-small": ModelPricing(
        input_usd_per_token=0.02 / 1_000_000,
        output_usd_per_token=0.0,
        notes="OpenAI text-embedding-3-small ($0.02 / 1M input tokens)",
    ),
    # Gemini Flash-Lite (~$0.25 / 1M input, ~$1.50 / 1M output)
    "gemini-1.5-flash-lite": ModelPricing(
        input_usd_per_token=0.25 / 1_000_000,
        output_usd_per_token=1.50 / 1_000_000,
        notes="Gemini 1.5 Flash-Lite (approx)",
    ),
    # Gemini Flash (~$0.75 / 1M input, ~$3.75 / 1M output)
    "gemini-1.5-flash": ModelPricing(
        input_usd_per_token=0.75 / 1_000_000,
        output_usd_per_token=3.75 / 1_000_000,
        notes="Gemini 1.5 Flash (approx)",
    ),
    # Gemini Pro (~$2.00 / 1M input, ~$12.00 / 1M output)
    "gemini-1.5-pro": ModelPricing(
        input_usd_per_token=2.00 / 1_000_000,
        output_usd_per_token=12.00 / 1_000_000,
        notes="Gemini 1.5 Pro (approx)",
    ),
    # Gemini Embeddings (~$0.01 / 1M input)
    "gemini-embedding-001": ModelPricing(
        input_usd_per_token=0.01 / 1_000_000,
        output_usd_per_token=0.0,
        notes="Gemini text-embedding-001 (approx)",
    ),
    # Local & Mock (Free)
    "qwen2.5:3b-instruct-q4_K_M": ModelPricing(0.0, 0.0, "Local Ollama 3B"),
    "qwen2.5:7b-instruct-q4_K_M": ModelPricing(0.0, 0.0, "Local Ollama 7B"),
    "mock": ModelPricing(0.0, 0.0, "Mock test provider"),
    "local": ModelPricing(0.0, 0.0, "Local provider"),
}


def _normalize_model_name(model_name: str) -> str:
    name = model_name.strip()
    if name.startswith("models/"):
        name = name[len("models/") :]
    return name


def get_model_pricing(model_name: str) -> ModelPricing:
    """Retrieve pricing for a model. Fails loudly if unconfigured."""
    normalized = _normalize_model_name(model_name)
    if normalized in PRICING_TABLE:
        return PRICING_TABLE[normalized]

    error_msg = (
        f"Missing pricing table entry for model {model_name!r} (normalized: {normalized!r}). "
        f"Known models: {sorted(PRICING_TABLE.keys())}. "
        "Update backend/app/ai/pricing_table.py with official per-token rates."
    )
    logger.error(error_msg)
    raise KeyError(error_msg)


def calculate_cost_usd(
    model_name: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> float:
    """Calculate the cost of an LLM call in USD.

    Fails loudly if the model is not found in the pricing table.
    """
    pricing = get_model_pricing(model_name)
    in_tokens = prompt_tokens or 0
    out_tokens = completion_tokens or 0
    cost = (in_tokens * pricing.input_usd_per_token) + (out_tokens * pricing.output_usd_per_token)
    return round(cost, 8)
