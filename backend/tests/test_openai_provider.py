"""Unit tests for OpenAIProvider contract (offline with mocked client)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai import APIStatusError, AuthenticationError, NotFoundError, RateLimitError
from pydantic import BaseModel

from app.ai.openai_provider import OpenAIProvider, _patch_schema_for_strict
from app.ai.provider import Message
from app.errors import LLMUnavailable, SchemaRepairFailed


class DecisionOutput(BaseModel):
    decision: str
    confidence: float


def _make_mock_usage(prompt_tokens: int = 10, completion_tokens: int = 5):
    usage = MagicMock()
    usage.prompt_tokens = prompt_tokens
    usage.completion_tokens = completion_tokens
    return usage


def _make_mock_response(
    text: str = "Hello",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
):
    res = MagicMock()
    res.choices = [MagicMock()]
    res.choices[0].message.content = text
    res.usage = _make_mock_usage(prompt_tokens, completion_tokens)
    return res


def _make_mock_stream_chunk(content: str | None):
    chunk = MagicMock()
    delta = MagicMock()
    delta.content = content
    chunk.choices = [MagicMock()]
    chunk.choices[0].delta = delta
    return chunk


def _make_api_error(status_code: int, message: str):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = {}
    resp.json.return_value = {"error": {"message": message}}
    return APIStatusError(
        message=message,
        response=resp,
        body={"error": {"message": message}},
    )


def _make_auth_error(message: str = "Invalid API key"):
    resp = MagicMock()
    resp.status_code = 401
    resp.headers = {}
    return AuthenticationError(
        message=message,
        response=resp,
        body={"error": {"message": message}},
    )


def _make_not_found_error(model: str = "gpt-99"):
    resp = MagicMock()
    resp.status_code = 404
    resp.headers = {}
    return NotFoundError(
        message=f"Model {model} not found",
        response=resp,
        body={"error": {"message": f"Model {model} not found"}},
    )


def _make_rate_limit_error():
    resp = MagicMock()
    resp.status_code = 429
    resp.headers = {"retry-after": "1"}
    return RateLimitError(
        message="Rate limit exceeded",
        response=resp,
        body={"error": {"message": "Rate limit exceeded"}},
    )


@pytest.fixture
def mock_openai_client():
    client = MagicMock()
    client.chat = MagicMock()
    client.chat.completions = MagicMock()
    client.embeddings = MagicMock()
    client.models = MagicMock()
    return client


async def test_openai_provider_plain_chat(mock_openai_client):
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_make_mock_response("Product sense question?", 12, 6)
    )
    provider = OpenAIProvider(api_key="test-key", model="gpt-4o", client=mock_openai_client)

    response = await provider.chat(
        [Message(role="user", content="Ask a question")],
        temperature=0.7,
    )
    assert response.text == "Product sense question?"
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 6
    assert response.repaired is False
    assert response.model == "gpt-4o"


async def test_openai_provider_json_schema_valid(mock_openai_client):
    valid_json = '{"decision": "proceed", "confidence": 0.9}'
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_make_mock_response(valid_json, 15, 8)
    )
    provider = OpenAIProvider(api_key="test-key", model="gpt-4o-mini", client=mock_openai_client)

    response = await provider.chat(
        [Message(role="user", content="Classify this")],
        temperature=0.0,
        json_schema=DecisionOutput,
    )
    assert response.repaired is False
    parsed = DecisionOutput.model_validate_json(response.text)
    assert parsed.decision == "proceed"
    assert parsed.confidence == 0.9


async def test_openai_provider_json_schema_repair_retry_success(mock_openai_client):
    invalid_json = '{"invalid": "format"}'
    valid_json = '{"decision": "retry_fixed", "confidence": 0.85}'
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=[
            _make_mock_response(invalid_json, 15, 5),
            _make_mock_response(valid_json, 25, 8),
        ]
    )
    provider = OpenAIProvider(api_key="test-key", model="gpt-4o-mini", client=mock_openai_client)

    response = await provider.chat(
        [Message(role="user", content="Classify this")],
        temperature=0.0,
        json_schema=DecisionOutput,
    )
    assert response.repaired is True
    assert mock_openai_client.chat.completions.create.call_count == 2
    parsed = DecisionOutput.model_validate_json(response.text)
    assert parsed.decision == "retry_fixed"


async def test_openai_provider_json_schema_repair_failed_raises(mock_openai_client):
    invalid_json = '{"still_not": "valid"}'
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_make_mock_response(invalid_json, 15, 5)
    )
    provider = OpenAIProvider(api_key="test-key", model="gpt-4o-mini", client=mock_openai_client)

    with pytest.raises(SchemaRepairFailed):
        await provider.chat(
            [Message(role="user", content="Classify this")],
            temperature=0.0,
            json_schema=DecisionOutput,
        )


async def test_openai_provider_rate_limit_retries_and_succeeds(mock_openai_client):
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=[
            _make_rate_limit_error(),
            _make_mock_response("Success on retry", 10, 4),
        ]
    )
    provider = OpenAIProvider(api_key="test-key", model="gpt-4o", client=mock_openai_client)

    response = await provider.chat(
        [Message(role="user", content="Hello")],
        temperature=0.7,
    )
    assert response.text == "Success on retry"
    assert mock_openai_client.chat.completions.create.call_count == 2


async def test_openai_provider_auth_failure_raises_actionable_error(mock_openai_client):
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=_make_auth_error("Invalid API key")
    )
    provider = OpenAIProvider(api_key="bad-key", model="gpt-4o", client=mock_openai_client)

    with pytest.raises(LLMUnavailable) as exc:
        await provider.chat([Message(role="user", content="Hi")], temperature=0.7)
    assert "OPENAI_API_KEY" in str(exc.value)
    assert mock_openai_client.chat.completions.create.call_count == 1


async def test_openai_provider_model_not_found_raises_actionable_error(
    mock_openai_client,
):
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=_make_not_found_error("gpt-99-nonexistent")
    )
    provider = OpenAIProvider(
        api_key="test-key", model="gpt-99-nonexistent", client=mock_openai_client
    )

    with pytest.raises(LLMUnavailable) as exc:
        await provider.chat([Message(role="user", content="Hi")], temperature=0.7)
    assert "gpt-99-nonexistent" in str(exc.value)
    assert mock_openai_client.chat.completions.create.call_count == 1


async def test_openai_provider_temperature_unsupported_retries_without(mock_openai_client):
    """A 400 error referencing temperature should retry exactly once without temperature and cache."""
    # Reset cached models
    OpenAIProvider._models_without_temperature.clear()

    temp_error = _make_api_error(400, "temperature is not supported for this model")
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=[
            temp_error,
            _make_mock_response("Success without temp", 10, 4),
            _make_mock_response("Second call without temp", 10, 4),
        ]
    )
    provider = OpenAIProvider(
        api_key="test-key", model="gpt-5-nano-test", client=mock_openai_client
    )

    # First call encounters 400, retries without temp, and caches
    response1 = await provider.chat(
        [Message(role="user", content="Hello")],
        temperature=0.7,
    )
    assert response1.text == "Success without temp"
    assert mock_openai_client.chat.completions.create.call_count == 2
    assert "gpt-5-nano-test" in OpenAIProvider._models_without_temperature

    # Verify the second attempt was made WITHOUT temperature
    second_call_kwargs = mock_openai_client.chat.completions.create.call_args_list[1]
    assert "temperature" not in second_call_kwargs.kwargs

    # Second call uses cached capability and makes ONLY 1 API call without temperature
    response2 = await provider.chat(
        [Message(role="user", content="Hello again")],
        temperature=0.7,
    )
    assert response2.text == "Second call without temp"
    assert mock_openai_client.chat.completions.create.call_count == 3
    third_call_kwargs = mock_openai_client.chat.completions.create.call_args_list[2]
    assert "temperature" not in third_call_kwargs.kwargs


async def test_openai_provider_reasoning_model_gets_max_token_headroom(mock_openai_client):
    """A small max_tokens on a reasoning model must be padded so the visible completion isn't
    starved by hidden reasoning tokens. Non-reasoning models keep the exact cap."""
    from app.ai.openai_provider import _REASONING_TOKEN_HEADROOM, _needs_reasoning_headroom

    assert _needs_reasoning_headroom("gpt-5-nano") is True
    assert _needs_reasoning_headroom("gpt-5") is True
    assert _needs_reasoning_headroom("o3-mini") is True
    assert _needs_reasoning_headroom("gpt-4o-mini") is False

    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_make_mock_response("ok", 10, 4)
    )

    reasoning = OpenAIProvider(api_key="k", model="gpt-5-nano", client=mock_openai_client)
    await reasoning.chat(
        [Message(role="user", content="hi")], temperature=0.3, max_tokens=120
    )
    sent = mock_openai_client.chat.completions.create.call_args.kwargs
    assert sent["max_completion_tokens"] == 120 + _REASONING_TOKEN_HEADROOM

    mock_openai_client.chat.completions.create.reset_mock()
    plain = OpenAIProvider(api_key="k", model="gpt-4o-mini", client=mock_openai_client)
    await plain.chat(
        [Message(role="user", content="hi")], temperature=0.3, max_tokens=120
    )
    sent = mock_openai_client.chat.completions.create.call_args.kwargs
    assert sent["max_completion_tokens"] == 120


async def test_openai_provider_no_max_tokens_unaffected_by_headroom(mock_openai_client):
    """When no cap is requested, no max_completion_tokens is sent regardless of model."""
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_make_mock_response("ok", 10, 4)
    )
    provider = OpenAIProvider(api_key="k", model="gpt-5-nano", client=mock_openai_client)
    await provider.chat([Message(role="user", content="hi")], temperature=0.3)
    sent = mock_openai_client.chat.completions.create.call_args.kwargs
    assert "max_completion_tokens" not in sent


async def test_openai_provider_stream_temperature_unsupported_retries_and_caches(mock_openai_client):
    """Stream should handle 400 temperature error, retry without temp, and cache capability."""
    OpenAIProvider._models_without_temperature.clear()

    async def _mock_stream(**kwargs):
        for content in ["Stream ", "success!"]:
            yield _make_mock_stream_chunk(content)

    temp_error = _make_api_error(400, "Unsupported parameter: temperature")
    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=[
            temp_error,
            _mock_stream(),
        ]
    )
    provider = OpenAIProvider(
        api_key="test-key", model="gpt-5-stream-test", client=mock_openai_client
    )

    chunks = []
    async for chunk in provider.stream([Message(role="user", content="Hi")], temperature=0.7):
        chunks.append(chunk)

    assert "".join(chunks) == "Stream success!"
    assert "gpt-5-stream-test" in OpenAIProvider._models_without_temperature
    assert mock_openai_client.chat.completions.create.call_count == 2
    second_call_kwargs = mock_openai_client.chat.completions.create.call_args_list[1]
    assert "temperature" not in second_call_kwargs.kwargs


async def test_openai_provider_streaming(mock_openai_client):
    async def _mock_stream(**kwargs):
        for content in ["Hello ", "world!"]:
            yield _make_mock_stream_chunk(content)

    mock_openai_client.chat.completions.create = AsyncMock(side_effect=_mock_stream)
    provider = OpenAIProvider(api_key="test-key", model="gpt-4o", client=mock_openai_client)

    chunks = []
    async for piece in provider.stream([Message(role="user", content="Hi")], temperature=0.7):
        chunks.append(piece)

    assert "".join(chunks) == "Hello world!"


async def test_openai_provider_health(mock_openai_client):
    model_obj = MagicMock()
    model_obj.id = "gpt-4o"
    mock_openai_client.models.list = AsyncMock(return_value=MagicMock(data=[model_obj]))
    provider = OpenAIProvider(api_key="test-key", model="gpt-4o", client=mock_openai_client)

    status = await provider.health()
    assert status["ok"] is True
    assert status["reachable"] is True
    assert status["model_present"] is True


async def test_openai_provider_health_model_not_present(mock_openai_client):
    model_obj = MagicMock()
    model_obj.id = "gpt-4o-mini"
    mock_openai_client.models.list = AsyncMock(return_value=MagicMock(data=[model_obj]))
    provider = OpenAIProvider(api_key="test-key", model="gpt-4o", client=mock_openai_client)

    status = await provider.health()
    assert status["ok"] is False
    assert status["reachable"] is True
    assert status["model_present"] is False


async def test_openai_provider_embed(mock_openai_client):
    emb1 = MagicMock()
    emb1.embedding = [0.1, 0.2, 0.3]
    emb2 = MagicMock()
    emb2.embedding = [0.4, 0.5, 0.6]
    mock_openai_client.embeddings.create = AsyncMock(return_value=MagicMock(data=[emb1, emb2]))
    provider = OpenAIProvider(
        api_key="test-key", model="text-embedding-3-small", client=mock_openai_client
    )

    result = await provider.embed(["hello", "world"])
    assert len(result) == 2
    assert result[0] == [0.1, 0.2, 0.3]
    assert result[1] == [0.4, 0.5, 0.6]


async def test_openai_provider_embed_empty_input(mock_openai_client):
    mock_openai_client.embeddings.create = AsyncMock()
    provider = OpenAIProvider(
        api_key="test-key", model="text-embedding-3-small", client=mock_openai_client
    )

    result = await provider.embed([])
    assert result == []
    mock_openai_client.embeddings.create.assert_not_called()


async def test_openai_provider_model_name_from_resolved_not_echoed(mock_openai_client):
    """Verify that response.model is the requested model, not an echo from the API."""
    res = _make_mock_response("test", 10, 5)
    mock_openai_client.chat.completions.create = AsyncMock(return_value=res)
    provider = OpenAIProvider(api_key="test-key", model="gpt-4o", client=mock_openai_client)

    response = await provider.chat([Message(role="user", content="test")], temperature=0.7)
    assert response.model == "gpt-4o"


async def test_openai_provider_response_model_does_not_leak_api_echo(
    mock_openai_client,
):
    """Simulate API returning a dated model snapshot; ensure we use the requested name."""
    res = _make_mock_response("test", 10, 5)
    mock_openai_client.chat.completions.create = AsyncMock(return_value=res)
    provider = OpenAIProvider(
        api_key="test-key",
        model="gpt-4o-2024-08-06",
        client=mock_openai_client,
    )

    response = await provider.chat([Message(role="user", content="test")], temperature=0.7)
    assert response.model == "gpt-4o-2024-08-06"


# ── Embedding contract: 1:1 input→output, order preserved ──────────────────


async def test_openai_provider_embed_nonempty_unchanged(mock_openai_client):
    """All-non-empty batches behave exactly as before (no regression)."""
    emb1 = MagicMock()
    emb1.embedding = [0.1, 0.2, 0.3]
    emb2 = MagicMock()
    emb2.embedding = [0.4, 0.5, 0.6]
    mock_openai_client.embeddings.create = AsyncMock(return_value=MagicMock(data=[emb1, emb2]))
    provider = OpenAIProvider(
        api_key="test-key", model="text-embedding-3-small", client=mock_openai_client
    )

    result = await provider.embed(["hello", "world"])
    assert len(result) == 2
    assert result[0] == [0.1, 0.2, 0.3]
    assert result[1] == [0.4, 0.5, 0.6]
    call_args = mock_openai_client.embeddings.create.call_args
    assert call_args.kwargs["input"] == ["hello", "world"]


async def test_openai_provider_embed_1to1_contract(mock_openai_client):
    """Provider must return exactly len(input) vectors in input order."""
    emb1, emb2, emb3 = MagicMock(), MagicMock(), MagicMock()
    emb1.embedding = [0.1, 0.2]
    emb2.embedding = [0.3, 0.4]
    emb3.embedding = [0.5, 0.6]
    mock_openai_client.embeddings.create = AsyncMock(
        return_value=MagicMock(data=[emb1, emb2, emb3])
    )
    provider = OpenAIProvider(
        api_key="test-key", model="text-embedding-3-small", client=mock_openai_client
    )

    result = await provider.embed(["alpha", "beta", "gamma"])
    assert len(result) == 3
    assert result[0] == [0.1, 0.2]
    assert result[1] == [0.3, 0.4]
    assert result[2] == [0.5, 0.6]
    # All inputs forwarded to API as-is
    call_args = mock_openai_client.embeddings.create.call_args
    assert call_args.kwargs["input"] == ["alpha", "beta", "gamma"]


async def test_openai_provider_embed_single_input(mock_openai_client):
    """Single input returns single output vector."""
    emb = MagicMock()
    emb.embedding = [0.7, 0.8]
    mock_openai_client.embeddings.create = AsyncMock(return_value=MagicMock(data=[emb]))
    provider = OpenAIProvider(
        api_key="test-key", model="text-embedding-3-small", client=mock_openai_client
    )

    result = await provider.embed(["only-one"])
    assert len(result) == 1
    assert result[0] == [0.7, 0.8]


# ── Regression tests for schema patching (OpenAI strict mode) ─────────────────


class AnalyzerLikeOutput(BaseModel):
    """Model similar to _AnalyzerLLMOutput with dict[str, Any] fields."""

    coverage_classifications: list[dict[str, Any]] = []
    strength_signals: list[dict[str, Any]] = []
    mode_specific_signals: dict[str, Any] = {}
    difficulty_snapshot: dict[str, float] = {}


class PlannerLikeOutput(BaseModel):
    """Model similar to _PlannerLLMOutput with dict[str, Any] fields."""

    target_dimension: str
    objective: str
    probing_policy: dict[str, Any] = {}


def test_patch_schema_adds_additional_properties_false_to_all_objects():
    """_patch_schema_for_strict must set additionalProperties: false on every
    object schema, including those generated from dict[str, Any] which have
    no explicit properties in the JSON schema."""
    schema = AnalyzerLikeOutput.model_json_schema()
    patched = _patch_schema_for_strict(schema.copy())

    # Top-level object
    assert patched.get("additionalProperties") is False
    assert "required" in patched
    assert set(patched["required"]) == set(patched["properties"].keys())

    # Nested dict[str, Any] -> object without properties
    # coverage_classifications: list[dict[str, Any]]
    items_schema = patched["properties"]["coverage_classifications"]["items"]
    assert items_schema.get("additionalProperties") is False

    # strength_signals: list[dict[str, Any]]
    items_schema = patched["properties"]["strength_signals"]["items"]
    assert items_schema.get("additionalProperties") is False

    # mode_specific_signals: dict[str, Any]
    signals_schema = patched["properties"]["mode_specific_signals"]
    assert signals_schema.get("additionalProperties") is False

    # difficulty_snapshot: dict[str, float]
    snapshot_schema = patched["properties"]["difficulty_snapshot"]
    assert snapshot_schema.get("additionalProperties") is False


def test_patch_schema_planner_like_output():
    """Test patching of Planner-like output with dict[str, Any] field."""
    schema = PlannerLikeOutput.model_json_schema()
    patched = _patch_schema_for_strict(schema.copy())

    # Top-level object
    assert patched.get("additionalProperties") is False

    # probing_policy: dict[str, Any]
    policy_schema = patched["properties"]["probing_policy"]
    assert policy_schema.get("additionalProperties") is False


def test_patch_schema_handles_anyof_oneof_allof():
    """Test that anyOf/oneOf/allOf arrays are recursively patched."""

    class WithUnion(BaseModel):
        value: int | str

    schema = WithUnion.model_json_schema()
    patched = _patch_schema_for_strict(schema.copy())

    # Should have anyOf array
    assert "anyOf" in patched["properties"]["value"]
    for variant in patched["properties"]["value"]["anyOf"]:
        # Each variant should be patched if it's an object
        if variant.get("type") == "object":
            assert variant.get("additionalProperties") is False


def test_patch_schema_handles_nested_arrays():
    """Test that array items are recursively patched."""

    class WithNestedArrays(BaseModel):
        matrix: list[list[dict[str, Any]]]

    schema = WithNestedArrays.model_json_schema()
    patched = _patch_schema_for_strict(schema.copy())

    # matrix -> items -> items -> dict[str, Any]
    inner_items = patched["properties"]["matrix"]["items"]["items"]
    assert inner_items.get("additionalProperties") is False
