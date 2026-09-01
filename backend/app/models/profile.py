from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base, utcnow


class CandidateProfile(Base):
    __tablename__ = "candidate_profiles"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: uuid4().hex)
    user_id: Mapped[str] = mapped_column(String(32), ForeignKey("users.id"), index=True)
    raw_resume_text: Mapped[str | None] = mapped_column(String, default=None)
    raw_jd_text: Mapped[str | None] = mapped_column(String, default=None)
    structured_profile: Mapped[dict] = mapped_column(JSON, default=dict)
    is_approved: Mapped[bool] = mapped_column(Boolean, default=False)
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    revisions: Mapped[list[CandidateProfileRevision]] = relationship(
        back_populates="profile",
        order_by="CandidateProfileRevision.version",
        cascade="all, delete-orphan",
    )


class CandidateProfileRevision(Base):
    __tablename__ = "candidate_profile_revisions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: uuid4().hex)
    profile_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("candidate_profiles.id", ondelete="CASCADE"), index=True
    )
    version: Mapped[int] = mapped_column(Integer)
    structured_profile: Mapped[dict] = mapped_column(JSON)
    edited_by: Mapped[str] = mapped_column(String(16))  # "user" or "system"
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    profile: Mapped[CandidateProfile] = relationship(back_populates="revisions")
