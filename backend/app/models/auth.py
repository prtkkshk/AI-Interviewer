"""Server-side session table (Phase 8).

A ``UserSession`` row is created on login and destroyed on logout.  The cookie
carries only the ``token``, which is a 32-byte random hex string that maps back
to this row.  Deleting the row invalidates the cookie — logout is real.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import DateTime, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base, utcnow

SESSION_TTL_DAYS = 14


def _session_expires() -> datetime:
    return datetime.now(UTC) + timedelta(days=SESSION_TTL_DAYS)


class UserSession(Base):
    """One row per active login.  Logout hard-deletes the row."""

    __tablename__ = "user_sessions"

    token: Mapped[str] = mapped_column(
        String(64), primary_key=True, default=lambda: uuid4().hex + uuid4().hex
    )
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_session_expires)
