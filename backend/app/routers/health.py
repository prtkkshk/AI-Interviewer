from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends

from app.ai.provider import LLMProvider, Message
from app.config import get_settings
from app.deps import get_provider

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "ok": True,
        "model_profile": settings.model_profile,
        "model_name": settings.resolved_model_name,
    }


@router.get("/health/llm")
async def health_llm(provider: LLMProvider = Depends(get_provider)) -> dict[str, Any]:
    """Reachable? Model pulled? How slow is this machine actually?"""
    status: dict[str, Any] = await provider.health()  # type: ignore[attr-defined]
    if not status.get("ok"):
        return status

    started = time.perf_counter()
    try:
        await provider.chat(
            [Message(role="user", content="Reply with the single word: ready")],
            temperature=0.0,
            max_tokens=5,
            timeout_s=90.0,
        )
        status["latency_ms"] = int((time.perf_counter() - started) * 1000)
    except Exception as exc:  # noqa: BLE001 - health reports, never raises
        status["ok"] = False
        status["error"] = str(exc)
    return status
