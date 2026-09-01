from __future__ import annotations

from uuid import uuid4

from sqlalchemy import Boolean, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class QuestionBank(Base):
    """Curated seed questions plus AI-generated variants of them.

    PRD s7.3: the model generates variations of seeds; it never invents questions from
    scratch. ``parent_question_id`` is how that provenance stays auditable.
    """

    __tablename__ = "question_bank"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: uuid4().hex)
    role: Mapped[str] = mapped_column(String(16), index=True)
    mode: Mapped[str] = mapped_column(String(24), index=True)
    competency: Mapped[str] = mapped_column(String(64), index=True)
    text: Mapped[str] = mapped_column(Text)
    source_type: Mapped[str] = mapped_column(String(16), default="curated")
    parent_question_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("question_bank.id"), default=None
    )
    difficulty: Mapped[str] = mapped_column(String(16), default="fresher")
    active: Mapped[bool] = mapped_column(Boolean, default=True)
