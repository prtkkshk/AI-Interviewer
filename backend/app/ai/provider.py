"""The LLM boundary.

Business logic depends on this Protocol and never on httpx or Ollama/OpenAI specifics.
That is what lets the entire default test suite run against ``MockProvider`` with zero
network calls (.agents/rules/testing-rules.md).
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from app.ai.pricing_table import calculate_cost_usd
from app.config import get_settings

try:
    from langsmith import traceable as _langsmith_traceable
except ImportError:  # pragma: no cover
    _langsmith_traceable = None  # type: ignore[assignment,misc]

logger = logging.getLogger("aic.llm")

# ContextVar for tracking the active session ID to accumulate cost live per call
active_session_id: ContextVar[str | None] = ContextVar("active_session_id", default=None)


@dataclass(slots=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(slots=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float = 0.0
    latency_ms: int = 0
    repaired: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    async def chat(
        self,
        messages: list[Message],
        *,
        temperature: float,
        json_schema: type[BaseModel] | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
        seed: int | None = None,
    ) -> LLMResponse: ...

    def stream(
        self,
        messages: list[Message],
        *,
        temperature: float,
        timeout_s: float | None = None,
    ) -> AsyncIterator[str]: ...

    async def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]: ...


_SESSION_COSTS: dict[str, float] = {}


def get_session_accumulated_cost(session_id: str) -> float:
    """Return in-memory tracked total cost in USD for a session."""
    return _SESSION_COSTS.get(session_id, 0.0)


def _record_live_session_cost(session_id: str, cost_usd: float) -> None:
    """Accumulate live LLM cost for a session.

    Persisted to interview_sessions.total_cost_usd at turn boundary
    by TurnController / LangGraphTurnController.
    """
    _SESSION_COSTS[session_id] = _SESSION_COSTS.get(session_id, 0.0) + cost_usd


def _filter_llm_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """LangSmith process_inputs: redact message content, keep metadata only."""
    if not isinstance(inputs, dict):
        return {}
    return {
        "prompt_name": inputs.get("prompt_name"),
        "prompt_version": inputs.get("prompt_version"),
        "temperature": inputs.get("temperature"),
        "max_tokens": inputs.get("max_tokens"),
        "has_json_schema": inputs.get("json_schema") is not None,
    }


# Apply @traceable when langsmith is installed and tracing is enabled.
# When tracing is off or langsmith is absent, this is a no-op passthrough.
async def _instrumented_call_base(
    provider: LLMProvider,
    prompt_name: str,
    prompt_version: int,
    messages: list[Message],
    **kwargs: Any,
) -> LLMResponse:
    """Single choke point for observability.

    Records prompt name/version, model, latency, tokens, cost, and repair status.
    Message bodies are logged only when AIC_DEBUG_PROMPTS=1 (PRD s10).
    """
    settings = get_settings()
    started = time.perf_counter()
    response = await provider.chat(messages, **kwargs)
    response.latency_ms = int((time.perf_counter() - started) * 1000)

    # Compute cost from pricing table (fails loud on unknown configured models)
    response.cost_usd = calculate_cost_usd(
        response.model, response.prompt_tokens, response.completion_tokens
    )

    # Live update session cost if active_session_id context is set
    current_sid = active_session_id.get()
    if current_sid and response.cost_usd > 0:
        _record_live_session_cost(current_sid, response.cost_usd)

    logger.info(
        "llm_call",
        extra={
            "prompt": prompt_name,
            "prompt_version": prompt_version,
            "model": response.model,
            "latency_ms": response.latency_ms,
            "repaired": response.repaired,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "cost_usd": response.cost_usd,
        },
    )
    if settings.debug_prompts:  # pragma: no cover - local debugging only
        logger.debug("llm_bodies", extra={"messages": messages, "response": response.text})
    return response


# Instrumented entry point — @traceable when langsmith is available.
if _langsmith_traceable is not None:
    instrumented_call = _langsmith_traceable(  # type: ignore[misc]
        name="llm_call",
        run_type="llm",
        process_inputs=_filter_llm_inputs,
    )(_instrumented_call_base)
else:  # pragma: no cover
    instrumented_call = _instrumented_call_base  # type: ignore[assignment]
