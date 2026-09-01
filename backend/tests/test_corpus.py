"""Unit tests for corpus schema validation, YAML loading, DB syncing, and embedding generation."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, select, update
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai.mock import MockProvider
from app.db import Base
from app.models.corpus import CorpusChunk, CorpusEmbedding
from app.models.enums import ChunkRole, ChunkSourceType, ChunkType
from app.schemas.corpus import CorpusChunkSchema
from app.services.corpus_service import (
    build_or_update_embeddings,
    get_active_chunks,
    load_chunks_from_yaml,
    sync_corpus_to_db,
)


@pytest.fixture
def in_memory_db() -> Session:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


def test_corpus_chunk_schema_validation() -> None:
    # Valid chunk
    valid = CorpusChunkSchema(
        id="im_test_move_01",
        title="Test Move",
        type=ChunkType.INTERVIEWER_MOVE,
        role=ChunkRole.BOTH,
        competency_tags=["product_sense", "tradeoffs"],
        difficulty="fresher",
        text="When a candidate ignores constraints, ask for an MVP trade-off.",
        source_type=ChunkSourceType.SYNTHESIZED,
        source_note="Test note",
        active=True,
    )
    assert valid.id == "im_test_move_01"
    assert valid.type == ChunkType.INTERVIEWER_MOVE
    assert len(valid.competency_tags) == 2

    # Invalid ID
    with pytest.raises(ValueError, match="Invalid chunk ID"):
        CorpusChunkSchema(
            id="bad id with spaces!",
            type=ChunkType.FRAMEWORK,
            competency_tags=["metrics"],
            text="Valid text here for testing.",
            source_type=ChunkSourceType.AUTHORED,
            source_note="Test note",
        )

    # Missing competency tags
    with pytest.raises(ValueError, match="at least one competency tag"):
        CorpusChunkSchema(
            id="qp_test_01",
            type=ChunkType.QUESTION_PATTERN,
            competency_tags=[],
            text="Valid text here for testing.",
            source_type=ChunkSourceType.AUTHORED,
            source_note="Test note",
        )

    # Empty text
    with pytest.raises(ValueError, match="at least 10 characters"):
        CorpusChunkSchema(
            id="qp_test_02",
            type=ChunkType.QUESTION_PATTERN,
            competency_tags=["metrics"],
            text="short",
            source_type=ChunkSourceType.AUTHORED,
            source_note="Test note",
        )


def test_load_seed_corpus_from_yaml() -> None:
    chunks = load_chunks_from_yaml()
    assert len(chunks) >= 150, f"Expected at least 150 chunks, found {len(chunks)}"

    # Check all 5 types are present
    types_found = {c.type for c in chunks}
    expected_types = {
        ChunkType.QUESTION_PATTERN,
        ChunkType.FRAMEWORK,
        ChunkType.INTERVIEWER_MOVE,
        ChunkType.CASE_ARCHETYPE,
        ChunkType.ANSWER_EXEMPLAR,
    }
    assert expected_types.issubset(types_found), f"Missing types: {expected_types - types_found}"

    # Check all 3 roles are represented
    roles_found = {c.role for c in chunks}
    assert ChunkRole.PM in roles_found
    assert ChunkRole.AI_PM in roles_found
    assert ChunkRole.BOTH in roles_found

    # Check every chunk has valid non-empty attributes and is inactive pending owner review
    for c in chunks:
        assert c.id
        assert len(c.text) >= 10
        assert len(c.competency_tags) >= 1
        assert c.source_note
        assert c.active is False  # All seed chunks pending owner review gate


def test_sync_corpus_to_db(in_memory_db: Session) -> None:
    result = sync_corpus_to_db(in_memory_db)
    assert result["loaded"] >= 150
    assert result["inserted"] >= 150
    assert result["active"] == 0  # Pending review

    # Query DB directly
    db_chunks = in_memory_db.execute(select(CorpusChunk)).scalars().all()
    assert len(db_chunks) == result["loaded"]

    # Re-syncing should update, not re-insert duplicates
    re_result = sync_corpus_to_db(in_memory_db)
    assert re_result["inserted"] == 0
    assert re_result["updated"] == result["loaded"]


@pytest.mark.asyncio
async def test_build_or_update_embeddings(in_memory_db: Session) -> None:
    # First sync seed chunks
    sync_corpus_to_db(in_memory_db)

    # Build embeddings with MockProvider
    mock_provider = MockProvider()
    count = await build_or_update_embeddings(
        in_memory_db, mock_provider, active_only=False, batch_size=64
    )
    assert count >= 150

    # Verify embeddings exist in DB
    db_embs = in_memory_db.execute(select(CorpusEmbedding)).scalars().all()
    assert len(db_embs) == count
    for emb in db_embs:
        assert emb.dim == 256
        assert len(emb.vector_bytes) == 256 * 4  # float32 = 4 bytes


def test_get_active_chunks_filtering(in_memory_db: Session) -> None:
    sync_corpus_to_db(in_memory_db)
    in_memory_db.execute(update(CorpusChunk).values(active=True))
    in_memory_db.commit()

    # Filter by PM role
    pm_chunks = get_active_chunks(in_memory_db, role=ChunkRole.PM)
    assert len(pm_chunks) > 0
    for c in pm_chunks:
        assert c.role in (ChunkRole.PM, ChunkRole.BOTH)

    # Filter by AI_PM role
    ai_pm_chunks = get_active_chunks(in_memory_db, role=ChunkRole.AI_PM)
    assert len(ai_pm_chunks) > 0
    for c in ai_pm_chunks:
        assert c.role in (ChunkRole.AI_PM, ChunkRole.BOTH)

    # Filter by type
    frameworks = get_active_chunks(in_memory_db, chunk_types=[ChunkType.FRAMEWORK])
    assert len(frameworks) > 0
    for c in frameworks:
        assert c.type == ChunkType.FRAMEWORK
