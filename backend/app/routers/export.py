"""Data export router.

PRD s10: Full data export endpoint allowing the candidate to download all their
stored data as JSON.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import current_user_id
from app.services.export_service import export_user_data

router = APIRouter(prefix="/api/export", tags=["export"])


@router.get("", response_model=dict[str, Any])
def export_data(
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> dict[str, Any]:
    """Return the current user's complete data graph as JSON."""
    return export_user_data(db, user_id=user_id)
