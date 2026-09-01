"""Ollama HTTP provider.

One connection retry and one JSON-repair retry. Then it raises. Two repairs would hide a
schema the model genuinely cannot satisfy and double the latency on a CPU-only machine
(.agents/rules/ai-prompt-rules.md s3).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from app.ai.provider import LLMResponse, Message
from app.config import get_settings
from app.errors import LLMUnavailable, SchemaRepairFailed


class OllamaProvider:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        num_ctx: int | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.resolved_model_name
        self.num_ctx = num_ctx or settings.profile.num_ctx
        self.default_timeout = settings.llm_timeout_s

    def _options(self, temperature: float, seed: int | None, max_tokens: int | None) -> dict:
        options: dict[str, Any] = {
            "temperature": temperature,
            "top_p": 0.9 if temperature > 0 else 1.0,
            "num_ctx": self.num_ctx,
        }
        if seed is not None:
            options["seed"] = seed
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        return options

    async def chat(
        self,
        messages: list[Message],
        *,
        temperature: float,
        json_schema: type[BaseModel] | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": self._options(temperature, seed, max_tokens),
        }
        if json_schema is not None:
            payload["format"] = json_schema.model_json_schema()

        raw = await self._post(payload, timeout_s)
        text = raw.get("message", {}).get("content", "")

        repaired = False
        if json_schema is not None:
            try:
                json_schema.model_validate_json(text)
            except (ValidationError, ValueError) as first_error:
                repaired = True
                repair_payload = dict(payload)
                repair_payload["messages"] = [
                    *payload["messages"],
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": (
                            "That response did not match the required JSON schema.\n"
                            f"Validation error: {first_error}\n"
                            "Reply with ONLY the corrected JSON object. No prose, no markdown."
                        ),
                    },
                ]
                raw = await self._post(repair_payload, timeout_s)
                text = raw.get("message", {}).get("content", "")
                try:
                    json_schema.model_validate_json(text)
                except (ValidationError, ValueError) as second_error:
                    raise SchemaRepairFailed(
                        f"{json_schema.__name__} invalid after one repair: {second_error}"
                    ) from second_error

        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=raw.get("prompt_eval_count"),
            completion_tokens=raw.get("eval_count"),
            repaired=repaired,
        )

    async def _post(self, payload: dict, timeout_s: float | None) -> dict:
        timeout = timeout_s or self.default_timeout
        last_error: Exception | None = None
        for _attempt in range(2):  # one retry on transport failure
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    response = await client.post(f"{self.base_url}/api/chat", json=payload)
                    response.raise_for_status()
                    return response.json()
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_error = exc
            except httpx.HTTPStatusError as exc:
                raise LLMUnavailable(
                    f"Ollama returned {exc.response.status_code}. "
                    f"Is model {self.model!r} pulled? Try: ollama pull {self.model}"
                ) from exc
        if isinstance(last_error, httpx.TimeoutException):
            raise LLMUnavailable(
                f"Ollama request timed out after {timeout}s at {self.base_url}. "
                "Is Ollama responsive?"
            ) from last_error
        raise LLMUnavailable(
            f"Could not reach Ollama at {self.base_url}. Is the service running? ({last_error})"
        )

    async def stream(
        self,
        messages: list[Message],
        *,
        temperature: float,
        timeout_s: float | None = None,
    ) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": self._options(temperature, None, None),
        }
        timeout = timeout_s or self.default_timeout
        try:
            async with (
                httpx.AsyncClient(timeout=timeout) as client,
                client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response,
            ):
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    piece = chunk.get("message", {}).get("content", "")
                    if piece:
                        yield piece
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            raise LLMUnavailable(f"Ollama stream failed: {exc}") from exc

    async def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        """Generate text embeddings using Ollama embed endpoint or deterministic fallback."""
        if not texts:
            return []
        target_model = model or self.model
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                res = await client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": target_model, "input": texts},
                )
                if res.status_code == 200:
                    data = res.json()
                    if "embeddings" in data:
                        return data["embeddings"]
        except Exception:
            pass

        # Deterministic fallback when Ollama embedding model is not present
        from app.ai.mock import MockProvider

        return await MockProvider().embed(texts)

    async def health(self) -> dict[str, Any]:
        """Reachability + is the configured model actually pulled."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                tags = [m["name"] for m in response.json().get("models", [])]
        except Exception as exc:  # noqa: BLE001 - health endpoint reports, never raises
            return {"ok": False, "reachable": False, "error": str(exc), "model": self.model}

        present = any(t == self.model or t.split(":")[0] == self.model.split(":")[0] for t in tags)
        return {
            "ok": present,
            "reachable": True,
            "model": self.model,
            "model_present": present,
            "available": tags,
            "hint": None if present else f"Run: ollama pull {self.model}",
        }
