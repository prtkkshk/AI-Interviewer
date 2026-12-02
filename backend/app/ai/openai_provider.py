"""OpenAI provider using the official openai SDK.

Implements the LLMProvider protocol. Uses Structured Outputs (strict JSON schema)
as primary path with one defensive repair retry fallback.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any, ClassVar

from openai import (
    APIConnectionError,
    APIStatusError,
    AsyncOpenAI,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from app.ai.provider import LLMResponse, Message
from app.config import get_settings
from app.errors import LLMUnavailable, SchemaRepairFailed

logger = logging.getLogger("aic.openai")

# Reasoning-capable OpenAI models spend hidden "reasoning" tokens that count
# against ``max_completion_tokens``. A small caller-supplied cap (e.g. 120 for a
# short follow-up) is then entirely consumed by reasoning and the visible
# completion comes back empty. When a cap is requested for one of these models
# we add headroom so the visible answer still fits. Callers that pass no cap are
# unaffected, and non-reasoning models keep the exact cap requested.
_REASONING_MODEL_PREFIXES: tuple[str, ...] = ("gpt-5", "o1", "o3", "o4")
_REASONING_TOKEN_HEADROOM = 6144


def _needs_reasoning_headroom(model: str) -> bool:
    m = model.lower()
    return any(m == p or m.startswith(p + "-") for p in _REASONING_MODEL_PREFIXES)


def _patch_schema_for_strict(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively patch a JSON schema dict to be compatible with OpenAI strict mode.

    Sets additionalProperties: false on every object, ensures required lists
    every property key in properties, removes disallowed keywords on $ref objects,
    and recursively processes definitions, properties, items, and union schemas.
    """
    if not isinstance(schema, dict):
        return schema

    # If $ref is present, remove keywords not allowed alongside $ref by OpenAI (e.g. default)
    if "$ref" in schema:
        schema.pop("default", None)

    # Process nested definitions first
    if "$defs" in schema and isinstance(schema["$defs"], dict):
        for def_name, def_schema in schema["$defs"].items():
            schema["$defs"][def_name] = _patch_schema_for_strict(def_schema)

    # If this is an object-type schema or has properties
    is_object = schema.get("type") == "object" or "properties" in schema
    if is_object:
        schema["additionalProperties"] = False
        if "properties" in schema and isinstance(schema["properties"], dict):
            # Set required to all property keys
            schema["required"] = list(schema["properties"].keys())
            # Recurse into each property
            for prop_name, prop_schema in schema["properties"].items():
                schema["properties"][prop_name] = _patch_schema_for_strict(prop_schema)
        elif "properties" not in schema:
            schema["properties"] = {}
            schema["required"] = []

    # Handle anyOf / oneOf / allOf arrays
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema and isinstance(schema[key], list):
            schema[key] = [_patch_schema_for_strict(s) for s in schema[key]]

    # Handle items in array schemas
    if "items" in schema:
        if isinstance(schema["items"], dict):
            schema["items"] = _patch_schema_for_strict(schema["items"])
        elif isinstance(schema["items"], list):
            schema["items"] = [_patch_schema_for_strict(item) for item in schema["items"]]

    # Handle prefixItems (tuple validation)
    if "prefixItems" in schema and isinstance(schema["prefixItems"], list):
        schema["prefixItems"] = [_patch_schema_for_strict(item) for item in schema["prefixItems"]]

    # Ensure additionalProperties is explicitly false for ALL object schemas
    if schema.get("type") == "object" and schema.get("additionalProperties") is not False:
        schema["additionalProperties"] = False

    return schema


class OpenAIProvider:
    """LLMProvider implementation for OpenAI chat completion models."""

    _models_without_temperature: ClassVar[set[str]] = {"gpt-5-nano"}

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key or settings.resolved_openai_api_key
        self.explicit_model = model
        self.default_timeout = settings.llm_timeout_s
        self._client = client

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            if not self.api_key:
                raise LLMUnavailable(
                    "OPENAI_API_KEY is not set. Please provide a valid OpenAI API key in .env."
                )
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                max_retries=0,
                timeout=self.default_timeout,
            )
        return self._client

    def _resolve_model(self, prompt_name: str | None = None, call_type: str | None = None) -> str:
        settings = get_settings()
        if self.explicit_model:
            return self.explicit_model
        if call_type in ("embedding", "embed"):
            return settings.profile.embedding_model
        if settings.model_name:
            return settings.model_name

        profile = settings.profile
        if call_type == "classifier" or (
            prompt_name and any(k in prompt_name for k in ("classify", "classifier", "critic"))
        ):
            return profile.classifier_model
        elif call_type == "evaluator" or (prompt_name and prompt_name.startswith("evaluator")):
            return profile.evaluator_model
        return profile.interviewer_model

    async def chat(
        self,
        messages: list[Message],
        *,
        temperature: float,
        json_schema: type[BaseModel] | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
        seed: int | None = None,
        prompt_name: str | None = None,
        call_type: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        resolved_model = model or self._resolve_model(prompt_name=prompt_name, call_type=call_type)
        timeout = timeout_s or self.default_timeout

        # Build the messages list
        formatted_messages: list[dict[str, str]] = [
            {"role": m.role, "content": m.content} for m in messages
        ]

        # Build base API call kwargs
        api_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": formatted_messages,
        }
        if resolved_model not in self._models_without_temperature:
            api_kwargs["temperature"] = temperature
        if max_tokens is not None:
            effective_max = max_tokens
            if _needs_reasoning_headroom(resolved_model):
                effective_max = max_tokens + _REASONING_TOKEN_HEADROOM
            api_kwargs["max_completion_tokens"] = effective_max
        if seed is not None:
            api_kwargs["seed"] = seed
        if _needs_reasoning_headroom(resolved_model):
            is_eval = call_type == "evaluator" or bool(
                prompt_name and prompt_name.startswith("evaluator")
            )
            api_kwargs["reasoning_effort"] = "low" if is_eval else "minimal"

        # JSON schema path: use Structured Outputs as primary
        if json_schema is not None:
            raw_schema = json_schema.model_json_schema()
            strict_schema = _patch_schema_for_strict(raw_schema)
            api_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": json_schema.__name__,
                    "schema": strict_schema,
                    "strict": True,
                },
            }

        # Make the API call with retry for temperature-unsupported errors
        self._last_usage: Any = None
        text = await self._call_with_temperature_retry(api_kwargs, timeout)
        repaired = False

        # JSON schema validation + one repair retry
        if json_schema is not None:
            try:
                json_schema.model_validate_json(text)
            except (ValidationError, ValueError) as first_error:
                repaired = True
                logger.warning(
                    "OpenAI response failed JSON schema validation: %s. Attempting repair retry. Raw text snippet: %s",
                    first_error,
                    text[-200:] if len(text) > 200 else text,
                )
                repair_messages = [
                    *formatted_messages,
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": (
                            "That response did not match the required JSON schema.\n"
                            f"Validation error: {first_error}\n"
                            "Reply with ONLY the corrected JSON object. "
                            "No prose, no markdown."
                        ),
                    },
                ]
                repair_kwargs = {
                    "model": resolved_model,
                    "messages": repair_messages,
                }
                if resolved_model not in self._models_without_temperature:
                    repair_kwargs["temperature"] = temperature
                if "reasoning_effort" in api_kwargs:
                    repair_kwargs["reasoning_effort"] = api_kwargs["reasoning_effort"]
                if json_schema is not None:
                    repair_kwargs["response_format"] = api_kwargs["response_format"]
                text = await self._call_with_temperature_retry(repair_kwargs, timeout)
                try:
                    json_schema.model_validate_json(text)
                except (ValidationError, ValueError) as second_error:
                    raise SchemaRepairFailed(
                        f"{json_schema.__name__} invalid after one repair retry: {second_error}"
                    ) from second_error

        # Extract token counts from the last API response
        usage = getattr(self, "_last_usage", None)
        prompt_tokens = usage.prompt_tokens if usage else None
        completion_tokens = usage.completion_tokens if usage else None

        # Use our resolved model name, not whatever OpenAI echoes back
        return LLMResponse(
            text=text,
            model=resolved_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            repaired=repaired,
        )

    async def _call_with_temperature_retry(self, api_kwargs: dict[str, Any], timeout: float) -> str:
        """Make the API call, retrying once without temperature if the model rejects it."""
        model = api_kwargs.get("model", "")
        try:
            return await self._call_api(api_kwargs, timeout)
        except APIStatusError as exc:
            if exc.status_code == 400 and _is_temperature_error(exc):
                logger.warning(
                    "Model does not support temperature parameter, retrying without it",
                    extra={"model": model},
                )
                if model:
                    self._models_without_temperature.add(model)
                retry_kwargs = {k: v for k, v in api_kwargs.items() if k != "temperature"}
                return await self._call_api(retry_kwargs, timeout)
            raise

    async def _call_api(self, api_kwargs: dict[str, Any], timeout: float) -> str:
        """Core API call with retry and error mapping."""
        last_error: Exception | None = None
        max_attempts = 5

        for attempt in range(max_attempts):
            try:
                raw_response = await asyncio.wait_for(
                    self.client.chat.completions.create(**api_kwargs),
                    timeout=timeout,
                )
                # Store usage for LLMResponse
                self._last_usage = raw_response.usage
                return raw_response.choices[0].message.content or ""
            except AuthenticationError as exc:
                raise LLMUnavailable(
                    f"OpenAI authentication failed: {exc}. Check OPENAI_API_KEY in .env."
                ) from exc
            except NotFoundError as exc:
                model = api_kwargs.get("model", "unknown")
                raise LLMUnavailable(f"OpenAI model {model!r} not found: {exc}.") from exc
            except RateLimitError as exc:
                last_error = exc
                if attempt < max_attempts - 1:
                    backoff = _extract_retry_after(exc) or 5.0
                    logger.warning(
                        f"OpenAI rate limit hit on attempt {attempt + 1}, "
                        f"backing off {backoff:.1f}s for retry"
                    )
                    await asyncio.sleep(backoff)
                    continue
            except APIConnectionError as exc:
                last_error = exc
                if attempt < max_attempts - 1:
                    logger.warning(
                        f"OpenAI connection error on attempt {attempt + 1}, retrying: {exc}",
                        extra={"attempt": attempt + 1, "model": api_kwargs.get("model")},
                    )
                    await asyncio.sleep(2.0)
                    continue
            except APIStatusError as exc:
                # Let 400 errors (temperature etc) propagate to caller
                if exc.status_code == 400:
                    raise
                last_error = exc
                if attempt < max_attempts - 1:
                    logger.warning(
                        f"Transient OpenAI error on attempt {attempt + 1}: {exc}",
                        extra={"attempt": attempt + 1, "model": api_kwargs.get("model")},
                    )
                    await asyncio.sleep(2.0)
                    continue
            except TimeoutError as exc:
                last_error = exc
                if attempt < max_attempts - 1:
                    logger.warning(
                        f"OpenAI request timed out on attempt {attempt + 1}",
                        extra={"model": api_kwargs.get("model"), "timeout_s": timeout},
                    )
                    await asyncio.sleep(2.0)
                    continue

        # Exhausted retries
        if isinstance(last_error, TimeoutError):
            raise LLMUnavailable(
                f"OpenAI request timed out after {timeout}s for model {api_kwargs.get('model')!r}."
            ) from last_error
        raise LLMUnavailable(
            f"Could not complete OpenAI call for model {api_kwargs.get('model')!r}: {last_error}"
        ) from last_error

    async def stream(
        self,
        messages: list[Message],
        *,
        temperature: float,
        timeout_s: float | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        resolved_model = model or self._resolve_model(call_type="interviewer")
        timeout = timeout_s or self.default_timeout
        formatted_messages: list[dict[str, str]] = [
            {"role": m.role, "content": m.content} for m in messages
        ]
        api_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": formatted_messages,
            "stream": True,
        }
        if resolved_model not in self._models_without_temperature:
            api_kwargs["temperature"] = temperature

        try:
            stream = await asyncio.wait_for(
                self.client.chat.completions.create(**api_kwargs),
                timeout=timeout,
            )
            async for chunk in stream:  # type: ignore[union-attr]
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
        except APIStatusError as exc:
            if exc.status_code == 400 and _is_temperature_error(exc):
                if resolved_model:
                    self._models_without_temperature.add(resolved_model)
                api_kwargs.pop("temperature", None)
                try:
                    stream = await asyncio.wait_for(
                        self.client.chat.completions.create(**api_kwargs),
                        timeout=timeout,
                    )
                    async for chunk in stream:  # type: ignore[union-attr]
                        delta = chunk.choices[0].delta
                        if delta.content:
                            yield delta.content
                    return
                except Exception as retry_exc:  # noqa: BLE001
                    raise LLMUnavailable(
                        f"OpenAI stream retry failed for model {resolved_model!r}: {retry_exc}"
                    ) from retry_exc
            raise LLMUnavailable(
                f"OpenAI stream failed for model {resolved_model!r}: {exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise LLMUnavailable(
                f"OpenAI stream failed for model {resolved_model!r}: {exc}"
            ) from exc

    async def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        """Generate text embeddings using OpenAI embedding model.

        Contract: returns exactly ``len(texts)`` vectors in input order.
        Callers must prevent empty/whitespace-only strings from reaching this
        method — the retrieval layer enforces that guard.
        """
        if not texts:
            return []

        resolved_model = model or self._resolve_model(call_type="embedding")
        try:
            response = await self.client.embeddings.create(
                model=resolved_model,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as exc:  # noqa: BLE001
            raise LLMUnavailable(
                f"OpenAI embed failed for model {resolved_model!r}: {exc}"
            ) from exc

    async def health(self) -> dict[str, Any]:
        """Health and reachability probe for OpenAI API."""
        try:
            model = self._resolve_model(call_type="interviewer")
            response = await asyncio.wait_for(self.client.models.list(), timeout=30.0)
            available_ids = [m.id for m in response.data]
            present = any(m.id == model for m in response.data)
            return {
                "ok": present,
                "reachable": True,
                "model": model,
                "model_present": present,
                "available_count": len(available_ids),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "reachable": False,
                "error": str(exc),
                "model": self.explicit_model or "openai",
            }


def _extract_retry_after(exc: APIStatusError) -> float | None:
    """Try to read a Retry-After header from a rate limit error response."""
    try:
        retry_after = exc.response.headers.get("retry-after")
        if retry_after is not None:
            return float(retry_after)
    except Exception:  # noqa: BLE001
        pass
    return None


def _is_temperature_error(exc: APIStatusError) -> bool:
    """Check if a 400 error is about unsupported temperature."""
    msg = str(exc).lower()
    return (
        "temperature" in msg
        or "sampling" in msg
        or "unsupported parameter" in msg
        or "invalid parameter: temperature" in msg
    )
