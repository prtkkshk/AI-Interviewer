from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
from app.models.enums import ChunkRole, ChunkSourceType, ChunkType


class CorpusChunk(Base):
    """Corpus chunk storing structured interview patterns, frameworks, moves, archetypes, and exemplars."""

    __tablename__ = "corpus_chunks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    type: Mapped[ChunkType] = mapped_column(
        Enum(ChunkType, values_callable=lambda obj: [e.value for e in obj]),
        nullable=False,
        index=True,
    )
    role: Mapped[ChunkRole] = mapped_column(
        Enum(ChunkRole, values_callable=lambda obj: [e.value for e in obj]),
        nullable=False,
        default=ChunkRole.BOTH,
        index=True,
    )
    competency_tags: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    difficulty: Mapped[str] = mapped_column(String(64), nullable=False, default="fresher")
    text: Mapped[str] = mapped_column(Text, nullable=False)
    source_type: Mapped[ChunkSourceType] = mapped_column(
        Enum(ChunkSourceType, values_callable=lambda obj: [e.value for e in obj]),
        nullable=False,
    )
    source_note: Mapped[str] = mapped_column(Text, nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    embedding: Mapped[CorpusEmbedding | None] = relationship(
        "CorpusEmbedding",
        back_populates="chunk",
        uselist=False,
        cascade="all, delete-orphan",
    )


class CorpusEmbedding(Base):
    """Stores packed vector embeddings for fast in-process cosine similarity search."""

    __tablename__ = "corpus_embeddings"

    chunk_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("corpus_chunks.id", ondelete="CASCADE"),
        primary_key=True,
    )
    model_id: Mapped[str] = mapped_column(String(128), nullable=False)
    dim: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_bytes: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    chunk: Mapped[CorpusChunk] = relationship("CorpusChunk", back_populates="embedding")
