"""Unit tests for synthetic query building and in-process vector retrieval."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, update
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai.mock import MockProvider
from app.db import Base
from app.models.corpus import CorpusChunk
from app.models.enums import ChunkRole, ChunkType, Mode, Role
from app.services.corpus_service import (
    build_or_update_embeddings,
    sync_corpus_to_db,
)
from app.services.retrieval_service import RetrievalService


@pytest.fixture
def populated_db() -> Session:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine)
    session = session_factory()
    sync_corpus_to_db(session)
    # Activate chunks for retrieval test
    session.execute(update(CorpusChunk).values(active=True))
    session.commit()
    return session


def test_build_synthetic_query() -> None:
    query = RetrievalService.build_synthetic_query(
        role=Role.PM,
        mode=Mode.PRODUCT_SENSE,
        target_competency="user_empathy",
        recent_answer_snippet="I would design an MVP focusing on senior citizens needing grocery delivery.",
        plan_state_summary="Turn 2 of 5, weak persona definition",
    )
    assert "Role: pm" in query
    assert "Mode: product_sense" in query
    assert "Target Competency: user_empathy" in query
    assert "State: Turn 2 of 5" in query
    assert "Candidate Topic:" in query
    assert "senior citizens" in query


@pytest.mark.asyncio
async def test_retrieval_query_pm_product_sense(populated_db: Session) -> None:
    mock_provider = MockProvider()
    await build_or_update_embeddings(populated_db, mock_provider)

    query_text = RetrievalService.build_synthetic_query(
        role=Role.PM,
        mode=Mode.PRODUCT_SENSE,
        target_competency="product_sense",
        recent_answer_snippet="How to define user personas for a ride sharing feature in tier-2 cities.",
    )

    results = await RetrievalService.query(
        populated_db,
        mock_provider,
        query_text=query_text,
        role=Role.PM,
        target_competency="product_sense",
        k=5,
    )

    assert len(results) == 5
    for r in results:
        assert -1.0 <= r.similarity_score <= 1.05
        # Ensure role is PM or BOTH
        assert r.chunk.role in (ChunkRole.PM, ChunkRole.BOTH)

    # Scores should be sorted descending
    scores = [r.similarity_score for r in results]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_retrieval_query_ai_pm_hallucination(populated_db: Session) -> None:
    mock_provider = MockProvider()
    await build_or_update_embeddings(populated_db, mock_provider)

    query_text = RetrievalService.build_synthetic_query(
        role=Role.AI_PM,
        mode=Mode.STANDARD,
        target_competency="hallucination_mitigation",
        recent_answer_snippet="Medical AI scribe hallucinations and verifiable citations in doctor notes.",
    )

    results = await RetrievalService.query(
        populated_db,
        mock_provider,
        query_text=query_text,
        role=Role.AI_PM,
        target_competency="hallucination_mitigation",
        k=5,
    )

    assert len(results) == 5
    for r in results:
        assert r.chunk.role in (ChunkRole.AI_PM, ChunkRole.BOTH)

    # Competency or text should match domain
    tags_across_top = [tag for r in results for tag in r.chunk.competency_tags]
    assert any("ai" in t or "hallucination" in t or "trust" in t for t in tags_across_top)


@pytest.mark.asyncio
async def test_retrieval_type_filtering(populated_db: Session) -> None:
    mock_provider = MockProvider()
    await build_or_update_embeddings(populated_db, mock_provider)

    query_text = "Probing unstated assumptions and challenging trade-offs"
    results = await RetrievalService.query(
        populated_db,
        mock_provider,
        query_text=query_text,
        role=Role.PM,
        chunk_types=[ChunkType.INTERVIEWER_MOVE],
        k=4,
    )

    assert len(results) <= 4
    assert len(results) > 0
    for r in results:
        assert r.chunk.type == ChunkType.INTERVIEWER_MOVE


# ── Empty / whitespace query guards ─────────────────────────────────────────


class _EmbedRecorder:
    """Minimal provider stub that records every embed() call."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def chat(self, *a, **kw):  # pragma: no cover
        raise NotImplementedError

    async def stream(self, *a, **kw):  # pragma: no cover
        raise NotImplementedError

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        self.calls.append(list(texts))
        # Return a trivial 3-dim vector for each input so downstream code works.
        return [[0.1, 0.2, 0.3] for _ in texts]

    async def health(self) -> dict:  # pragma: no cover
        return {"ok": True}


@pytest.mark.asyncio
async def test_empty_query_skips_embedding_provider(populated_db: Session) -> None:
    """An empty query_text must never reach the embedding provider."""
    recorder = _EmbedRecorder()
    results = await RetrievalService.query(
        populated_db,
        recorder,
        query_text="",
        role=Role.PM,
    )
    assert results == []
    assert recorder.calls == []  # provider was never called


@pytest.mark.asyncio
async def test_whitespace_only_query_skips_embedding_provider(
    populated_db: Session,
) -> None:
    """A whitespace-only query_text must never reach the embedding provider."""
    recorder = _EmbedRecorder()
    results = await RetrievalService.query(
        populated_db,
        recorder,
        query_text="   \n  \t  ",
        role=Role.PM,
    )
    assert results == []
    assert recorder.calls == []


@pytest.mark.asyncio
async def test_nonempty_query_still_calls_provider(populated_db: Session) -> None:
    """A non-empty query must still call the embedding provider."""
    mock_provider = MockProvider()
    await build_or_update_embeddings(populated_db, mock_provider)

    _ = _EmbedRecorder()

    # We need a provider that embeds meaningful vectors; use MockProvider
    # but wrap to record calls.
    class _RecordingMock:
        def __init__(self, inner: MockProvider) -> None:
            self._inner = inner
            self.embed_calls: list[list[str]] = []

        async def chat(self, *a, **kw):  # pragma: no cover
            return await self._inner.chat(*a, **kw)

        async def stream(self, *a, **kw):  # pragma: no cover
            return self._inner.stream(*a, **kw)

        async def embed(self, texts: list[str], *, model: str | None = None):
            self.embed_calls.append(list(texts))
            return await self._inner.embed(texts, model=model)

        async def health(self) -> dict:  # pragma: no cover
            return {"ok": True}

    rec = _RecordingMock(MockProvider())
    _ = await RetrievalService.query(
        populated_db,
        rec,
        query_text="Product sense trade-offs for ride-sharing",
        role=Role.PM,
    )
    assert len(rec.embed_calls) == 1  # provider was called exactly once
    assert rec.embed_calls[0] == ["Product sense trade-offs for ride-sharing"]


@pytest.mark.asyncio
async def test_regression_empty_answer_does_not_crash_retrieval(
    populated_db: Session,
) -> None:
    """Reproduces the failure path that crashed the interviewer harness.

    In session_service._decide_next_turn(), when the dynamic interviewer path
    is active and the candidate answer is empty (or ``answer_text or ""`` yields
    ""), the query_text passed to RetrievalService.query() must not reach the
    embedding provider.  This regression test verifies the guard catches both
    the literal empty string and the whitespace-only variant.
    """
    recorder = _EmbedRecorder()

    # Simulates: query_text=answered_turn.answer_text or ""
    # when answer_text is None (edge) or empty string
    for empty_variant in ("", None, "   ", "\n", "\t"):
        query_text = empty_variant or ""
        results = await RetrievalService.query(
            populated_db,
            recorder,
            query_text=query_text,
            role=Role.PM,
        )
        assert results == [], f"Expected [] for query_text={query_text!r}"

    # The embedding provider must never have been called
    assert recorder.calls == [], (
        f"Embedding provider was called {len(recorder.calls)} times "
        f"with {recorder.calls}; expected 0 calls."
    )
