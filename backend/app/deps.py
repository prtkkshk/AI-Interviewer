"""Request dependencies.

Phase 8 replaces ``current_user_id`` with a real cookie-backed session. Every service already
takes ``user_id`` explicitly, so that swap touches routers only.
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import Cookie, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.ai.mock import MockProvider
from app.ai.ollama import OllamaProvider
from app.ai.provider import LLMProvider
from app.config import get_settings
from app.db import get_db
from app.models import User
from app.services.auth_service import get_user_from_token


@lru_cache
def _provider_singleton() -> LLMProvider:
    settings = get_settings()
    provider_type = settings.profile.provider_type
    if provider_type == "openai":
        from app.ai.openai_provider import OpenAIProvider

        return OpenAIProvider()
    elif provider_type == "gemini":
        from app.ai.gemini_provider import GeminiProvider

        return GeminiProvider()
    elif provider_type == "mock":
        return MockProvider()
    return OllamaProvider()


def get_provider() -> LLMProvider:
    """Overridden with MockProvider in tests; that override is what keeps the suite offline."""
    return _provider_singleton()


def get_current_user(
    session_token: str | None = Cookie(default=None), db: Session = Depends(get_db)
) -> User:
    """Phase 8: Auth is real. If the session cookie is missing or invalid, 401."""
    if not session_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    user = get_user_from_token(db, session_token)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session"
        )
    return user


def current_user_id(user: User = Depends(get_current_user)) -> str:
    return user.id


def bootstrap() -> None:
    pass
