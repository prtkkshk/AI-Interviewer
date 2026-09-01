"""Tests for pricing table and cost calculations."""

from __future__ import annotations

import pytest

from app.ai.pricing_table import calculate_cost_usd, get_model_pricing


def test_gpt5_nano_pricing_calculation():
    # gpt-5-nano: $0.05 / 1M input, $0.40 / 1M output
    pricing = get_model_pricing("gpt-5-nano")
    assert pricing.input_usd_per_token == pytest.approx(0.05 / 1_000_000)
    assert pricing.output_usd_per_token == pytest.approx(0.40 / 1_000_000)

    cost = calculate_cost_usd("gpt-5-nano", prompt_tokens=1000, completion_tokens=500)
    expected = (1000 * 0.05 / 1_000_000) + (500 * 0.40 / 1_000_000)
    assert cost == pytest.approx(expected)


def test_text_embedding_3_small_pricing_calculation():
    # text-embedding-3-small: $0.02 / 1M input, $0.00 output
    cost = calculate_cost_usd("text-embedding-3-small", prompt_tokens=2000, completion_tokens=0)
    expected = 2000 * 0.02 / 1_000_000
    assert cost == pytest.approx(expected)


def test_local_and_mock_models_are_free():
    assert calculate_cost_usd("mock", 5000, 2000) == 0.0
    assert calculate_cost_usd("qwen2.5:3b-instruct-q4_K_M", 5000, 2000) == 0.0
    assert calculate_cost_usd("local", 5000, 2000) == 0.0


def test_unknown_model_fails_loudly():
    with pytest.raises(KeyError) as exc:
        calculate_cost_usd("unconfigured-model-xyz", 100, 100)
    assert "Missing pricing table entry" in str(exc.value)
