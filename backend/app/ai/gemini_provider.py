"""Gemini provider stub.

This is a minimal stub for the V2 feature flag foundation. The actual implementation
will be added in Phase 13 per design-v2.md §2.1.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel

from app.ai.provider import LLMResponse, Message
from app.config import get_settings


class GeminiProvider:
    """Gemini provider stub. Raises NotImplementedError for all operations.

    The actual implementation will be added in Phase 13.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.explicit_model = model
        self.default_timeout = settings.llm_timeout_s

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
        raise NotImplementedError(
            "GeminiProvider not yet implemented. Will be added in Phase 13. "
            "Use 'openai-fast', 'local', or 'mock' model profile for now."
        )

    async def stream(
        self,
        messages: list[Message],
        *,
        temperature: float,
        timeout_s: float | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        raise NotImplementedError("GeminiProvider not yet implemented. Will be added in Phase 13.")

    async def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        raise NotImplementedError("GeminiProvider not yet implemented. Will be added in Phase 13.")

    async def health(self) -> dict[str, Any]:
        return {
            "ok": False,
            "reachable": False,
            "error": "GeminiProvider not yet implemented",
            "model": "gemini",
        }


import os
