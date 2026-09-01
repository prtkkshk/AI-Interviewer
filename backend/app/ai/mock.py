"""Deterministic provider for tests. Zero network, instant, records every call."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

from pydantic import BaseModel

from app.ai.provider import LLMResponse, Message


class MockProvider:
    def __init__(
        self,
        responses: list[str] | None = None,
        router: Callable[[list[Message]], str] | None = None,
        model: str = "mock",
        stream_delay_s: float = 0.0,
    ) -> None:
        self._responses = list(responses or [])
        self._router = router
        self.model = model
        self.calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self._stream_delay_s = stream_delay_s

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
        self.calls.append(
            {"messages": messages, "temperature": temperature, "json_schema": json_schema}
        )
        if self._router is not None:
            text = self._router(messages)
        elif self._responses:
            text = self._responses.pop(0)
        else:
            text = "MOCK RESPONSE"
        return LLMResponse(text=text, model=self.model)

    async def stream(
        self,
        messages: list[Message],
        *,
        temperature: float,
        timeout_s: float | None = None,
    ) -> AsyncIterator[str]:
        """Stream tokens from the mock response.

        Phase 3.0.4: Records stream_calls for assertions.
        Supports configurable delay between tokens for testing.
        """
        self.stream_calls.append({"messages": messages, "temperature": temperature})
        response = await self.chat(messages, temperature=temperature)
        for word in response.text.split(" "):
            if self._stream_delay_s > 0:
                await asyncio.sleep(self._stream_delay_s)
            yield word + " "

    async def health(self) -> dict[str, Any]:
        return {"ok": True, "reachable": True, "model": self.model, "model_present": True}

    async def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        import hashlib
        import math

        results = []
        dim = 256
        for text in texts:
            vec = [0.0] * dim
            tokens = text.lower().split()
            if not tokens:
                tokens = ["empty"]
            for token in tokens:
                h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
                idx = h % dim
                sign = 1.0 if (h >> 8) & 1 else -1.0
                vec[idx] += sign
            full_h = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)
            for i in range(dim):
                shift = (full_h >> (i % 64)) & 0xFF
                vec[i] += (shift / 255.0) * 0.1
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            results.append([x / norm for x in vec])
        return results

    @property
    def last_prompt(self) -> str:
        return "\n".join(m.content for m in self.calls[-1]["messages"])
