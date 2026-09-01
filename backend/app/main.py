from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import get_settings
from app.db import Base, SessionLocal, engine
from app.errors import AICError
from app.logging_config import configure_logging
from app.routers import auth, competency, export, health, profiles, questions, sessions
from app.routers.v2 import sessions as v2_sessions
from app.services.question_service import load_seed_bank
from app.services.rubric_registry import registry
from app.services.scenario_service import load_scenarios

logger = logging.getLogger("aic")
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = get_settings()
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        inserted = load_seed_bank(db)
        content_dir = Path(__file__).resolve().parent / "content" / "rubrics"
        registry.load_all(content_dir)
        load_scenarios(db)
    finally:
        db.close()
    logger.info(
        "startup profile=%s model=%s seeded=%d rubrics=%d",
        settings.model_profile,
        settings.resolved_model_name,
        inserted,
        len(registry.dimensions),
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


app.include_router(auth.router)
app.include_router(health.router)
app.include_router(sessions.router)
app.include_router(profiles.router)
app.include_router(questions.router)
app.include_router(competency.router)
app.include_router(export.router)
app.include_router(v2_sessions.router)
