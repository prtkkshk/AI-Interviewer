from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from app.net import client_ip

from app.config import get_settings
from app.db import Base, SessionLocal, engine
from app.errors import AICError
from app.logging_config import configure_logging
from app.routers import admin, auth, competency, export, health, profiles, questions, sessions
from app.routers.v2 import sessions as v2_sessions
from app.services.question_service import load_seed_bank
from app.services.rubric_registry import registry
from app.services.scenario_service import load_scenarios

logger = logging.getLogger("aic")
limiter = Limiter(key_func=client_ip)


async def _ensure_corpus() -> None:
    """Load the interview corpus and build embeddings if any are missing (idempotent)."""
    from app.ai.openai_provider import OpenAIProvider
    from app.services.corpus_service import build_or_update_embeddings, sync_corpus_to_db

    settings = get_settings()
    db = SessionLocal()
    try:
        res = sync_corpus_to_db(db)
        from sqlalchemy import update

        from app.models.corpus import CorpusChunk

        db.execute(update(CorpusChunk).values(active=True))
        db.commit()
        if settings.profile.provider_type == "openai" and settings.resolved_openai_api_key:
            n = await build_or_update_embeddings(db, OpenAIProvider(), active_only=True)
            logger.info("corpus loaded=%s embedded_new=%s", res.get("loaded"), n)
        else:
            logger.warning("corpus loaded=%s, embeddings skipped (no OpenAI key/profile)", res)
    except Exception:  # noqa: BLE001 - never block startup
        logger.exception("corpus startup load failed")
    finally:
        db.close()


def _load_rubrics() -> int:
    registry.load_all(Path(__file__).resolve().parent / "content" / "rubrics")
    return len(registry.dimensions)


# Rubrics are in-memory YAML: load at import so serverless cold starts never skip it.
_load_rubrics()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = get_settings()
    if engine.dialect.name == "sqlite" and not os.environ.get("VERCEL"):
        # Local dev / tests: set everything up automatically.
        Base.metadata.create_all(bind=engine)
        db = SessionLocal()
        try:
            inserted = load_seed_bank(db)
            load_scenarios(db)
        finally:
            db.close()
        await _ensure_corpus()
    else:
        # Hosted Postgres: setup is a ONE-TIME step (GET /api/admin/setup). Never at cold start.
        from app.services.setup import corpus_ready

        inserted = 0
        if not corpus_ready():
            logger.warning("Corpus missing: run the one-time setup (/api/admin/setup).")
    logger.info(
        "startup profile=%s model=%s seeded=%d rubrics=%d",
        settings.model_profile,
        settings.resolved_model_name,
        inserted,
        _load_rubrics(),
    )
    yield


app = FastAPI(title="AI Interview Coach", version="0.1.0", lifespan=lifespan)
app.state.limiter = limiter

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(_request: Request, _exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={
            "code": "rate_limited",
            "message": "Rate limit exceeded. Please wait a moment before trying again.",
        },
    )


@app.exception_handler(AICError)
async def aic_error_handler(_request: Request, exc: AICError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.http_status, content={"code": exc.code, "message": str(exc)}
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail
    code = "http_error"
    message = str(detail)
    if isinstance(detail, dict):
        code = detail.get("code", "http_error")
        message = detail.get("message", str(detail))
    return JSONResponse(status_code=exc.status_code, content={"code": code, "message": message})


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled_exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "code": "internal_error",
            "message": "An unexpected error occurred. Please try again.",
        },
    )


app.include_router(admin.router)
app.include_router(auth.router)
app.include_router(health.router)
app.include_router(sessions.router)
app.include_router(profiles.router)
app.include_router(questions.router)
app.include_router(competency.router)
app.include_router(export.router)
app.include_router(v2_sessions.router)
