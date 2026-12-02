"""Daily total AI spend guard (all users combined)."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.errors import DailyLimitReached
from app.models.session import InterviewSession


def spent_today_usd(db: Session) -> float:
    start = datetime.now(UTC).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    total = db.execute(
        select(func.coalesce(func.sum(InterviewSession.total_cost_usd), 0.0)).where(
            InterviewSession.created_at >= start
        )
    ).scalar_one()
    return float(total or 0.0)


def check_daily_budget(db: Session) -> None:
    limit = get_settings().daily_spend_limit_usd
    if spent_today_usd(db) >= limit:
        raise DailyLimitReached(
            "Thanks for trying the AI Interview Coach! The demo has reached its daily "
            "usage limit to keep costs under control. Please come back tomorrow."
        )
