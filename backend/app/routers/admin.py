"""One-time setup endpoint, protected by AIC_SETUP_TOKEN."""

from __future__ import annotations

import secrets

from fastapi import APIRouter, HTTPException

from app.config import get_settings

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/setup")
async def setup(token: str = "") -> dict:
    expected = get_settings().setup_token
    if not expected:
        raise HTTPException(status_code=404, detail="Not found")
    if not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="Bad setup token")
    from app.services.setup import run_setup

    return {"ok": True, **(await run_setup())}
