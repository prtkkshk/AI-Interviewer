from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.provider import LLMProvider
from app.models.corpus import CorpusChunk, CorpusEmbedding
from app.models.enums import ChunkRole, ChunkType, Mode, Role
from app.schemas.corpus import CorpusChunkSchema, CorpusQueryResult

logger = logging.getLogger("aic.retrieval")


class RetrievalService:
    """In-process cosine similarity retrieval over corpus embeddings."""

    @staticmethod
    def _to_schema(chunk: CorpusChunk) -> CorpusChunkSchema:
        return CorpusChunkSchema(
            id=chunk.id,
            title=chunk.title,
            type=chunk.type,
            role=chunk.role,
            competency_tags=chunk.competency_tags,
            difficulty=chunk.difficulty,
            text=chunk.text,
            source_type=chunk.source_type,
            source_note=chunk.source_note,
            active=chunk.active,
            metadata=chunk.metadata_json or {},
        )

    @classmethod
    def build_synthetic_query(
        cls,
        *,
        role: Role | ChunkRole | str,
        mode: Mode | str | None = None,
        plan: Any | None = None,
        target_competency: str | None = None,
        recent_answer_snippet: str | None = None,
        plan_state_summary: str | None = None,
    ) -> str:
        """Construct a goal-oriented synthetic query conditioned on interview plan state."""
        if plan is not None:
            coverage = getattr(plan, "coverage", {})
            if not target_competency and coverage:
                weak = [
                    dim
                    for dim, cov in coverage.items()
                    if getattr(cov, "status", None) == "probed_weak"
                    or (isinstance(cov, dict) and cov.get("status") == "probed_weak")
                ]
                unprobed = [
                    dim
                    for dim, cov in coverage.items()
                    if getattr(cov, "status", None) == "unprobed"
                    or (isinstance(cov, dict) and cov.get("status") == "unprobed")
                ]
                if weak:
                    target_competency = weak[0]
                elif unprobed:
                    target_competency = unprobed[0]
            if not plan_state_summary and hasattr(plan, "difficulty_level"):
                plan_state_summary = f"Difficulty: {plan.difficulty_level}, Turns Left: {plan.turns_remaining_target}"
            if not recent_answer_snippet and getattr(plan, "rolling_summary", None):
                recent_answer_snippet = plan.rolling_summary

        parts: list[str] = []
        parts.append(f"Role: {role.value if hasattr(role, 'value') else str(role)}")
        if mode:
            parts.append(f"Mode: {mode.value if hasattr(mode, 'value') else str(mode)}")
        if target_competency:
            parts.append(f"Target Competency: {target_competency}")
        if plan_state_summary:
            parts.append(f"State: {plan_state_summary}")
        if recent_answer_snippet:
            # Include brief candidate snippet to capture topic context
            snippet = recent_answer_snippet.strip()
            if len(snippet) > 200:
                snippet = snippet[:200] + "..."
            parts.append(f"Candidate Topic: {snippet}")

        return " | ".join(parts)

    @classmethod
    async def query(
        cls,
        db: Session,
        provider: LLMProvider,
        query_text: str,
        *,
        role: Role | ChunkRole | str | None = None,
        chunk_types: list[ChunkType] | None = None,
        target_competency: str | None = None,
        k: int = 5,
        model: str | None = None,
    ) -> list[CorpusQueryResult]:
        """Perform cosine similarity search over active corpus embeddings."""
        # 0. Guard: skip semantic retrieval for empty / whitespace-only queries.
        #    Sending an empty string to an embedding provider (e.g. OpenAI) causes
        #    HTTP 400.  Returning [] preserves the existing "no retrieval" path.
        if not query_text or not query_text.strip():
            logger.debug("Skipping retrieval for empty/whitespace query_text (%r).", query_text)
            return []

        # 1. Generate query embedding
        vec_list = await provider.embed([query_text], model=model)
        if not vec_list or not vec_list[0]:
            logger.warning("Empty query embedding returned from provider.")
            return []

        query_vec = np.array(vec_list[0], dtype=np.float32)
        q_norm = np.linalg.norm(query_vec)
        if q_norm > 0:
            query_vec = query_vec / q_norm

        # 2. Fetch candidate chunks with embeddings
        stmt = (
            select(CorpusChunk, CorpusEmbedding)
            .join(CorpusEmbedding, CorpusChunk.id == CorpusEmbedding.chunk_id)
            .where(CorpusChunk.active.is_(True))
        )

        target_role_val: str | None = None
        if role:
            target_role_val = role.value if hasattr(role, "value") else str(role)

        if target_role_val and target_role_val != ChunkRole.BOTH.value:
            stmt = stmt.where(
                (CorpusChunk.role == target_role_val) | (CorpusChunk.role == ChunkRole.BOTH.value)
            )

        if chunk_types:
            type_vals = [t.value if hasattr(t, "value") else str(t) for t in chunk_types]
            stmt = stmt.where(CorpusChunk.type.in_(type_vals))

        rows = db.execute(stmt).all()
        if not rows:
            logger.info("No active embedded corpus chunks matched search filters.")
            return []

        # 3. In-process vector similarity computation
        results: list[tuple[float, CorpusChunk]] = []
        for chunk, emb in rows:
            if not emb.vector_bytes:
                continue

            chunk_vec = np.frombuffer(emb.vector_bytes, dtype=np.float32)
            if len(chunk_vec) != len(query_vec):
                # Dimension mismatch between models, skip or warn
                continue

            # Dot product is cosine similarity for normalized vectors
            sim = float(np.dot(query_vec, chunk_vec))

            # Optional soft boost for explicit competency match
            if target_competency:
                comp_lower = target_competency.lower()
                if any(comp_lower in tag.lower() for tag in chunk.competency_tags):
                    sim += 0.05

            results.append((sim, chunk))

        # 4. Sort descending by similarity
        results.sort(key=lambda x: x[0], reverse=True)

        top_k = results[:k]
        return [
            CorpusQueryResult(
                chunk=cls._to_schema(chunk),
                similarity_score=round(score, 4),
            )
            for score, chunk in top_k
        ]
