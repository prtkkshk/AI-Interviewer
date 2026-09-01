"""Question fingerprinting and deduplication service.

Embeds asked questions and checks cosine similarity against prior questions in the session
to prevent repetitive or semantically identical questions.
"""

from __future__ import annotations

import logging

import numpy as np

from app.ai.provider import LLMProvider
from app.schemas.interview_plan import InterviewPlanState, QuestionFingerprint

logger = logging.getLogger(__name__)

DEFAULT_DEDUP_SIMILARITY_THRESHOLD = 0.82


async def check_question_duplicate(
    candidate_question: str,
    asked_fingerprints: list[QuestionFingerprint],
    provider: LLMProvider,
    threshold: float = DEFAULT_DEDUP_SIMILARITY_THRESHOLD,
) -> tuple[bool, float, QuestionFingerprint | None]:
    """Checks if candidate_question is a semantic duplicate of any previously asked question.

    Returns:
        (is_duplicate, max_similarity_score, matched_fingerprint)
    """
    if not asked_fingerprints or not candidate_question.strip():
        return False, 0.0, None

    # Embed candidate question
    vectors = await provider.embed([candidate_question])
    if not vectors or not vectors[0]:
        return False, 0.0, None

    cand_vec = np.array(vectors[0], dtype=np.float32)
    cand_norm = np.linalg.norm(cand_vec)
    if cand_norm > 0:
        cand_vec = cand_vec / cand_norm

    max_sim = -1.0
    matched_fp: QuestionFingerprint | None = None

    for fp in asked_fingerprints:
        if not fp.embedding:
            # Lazy embed if missing
            fp_vecs = await provider.embed([fp.question_text])
            if fp_vecs and fp_vecs[0]:
                fp.embedding = fp_vecs[0]
            else:
                continue

        fp_vec = np.array(fp.embedding, dtype=np.float32)
        fp_norm = np.linalg.norm(fp_vec)
        if fp_norm > 0:
            fp_vec = fp_vec / fp_norm

        sim = float(np.dot(cand_vec, fp_vec))
        if sim > max_sim:
            max_sim = sim
            matched_fp = fp

    is_dup = max_sim >= threshold
    if is_dup and matched_fp:
        logger.info(
            "Dedup check flagged duplicate question (score: %.3f >= %.3f). Matches turn %d: '%s'",
            max_sim,
            threshold,
            matched_fp.turn_index,
            matched_fp.question_text[:60],
        )

    return is_dup, max(0.0, max_sim), matched_fp if is_dup else None


async def record_asked_question(
    plan: InterviewPlanState,
    question_text: str,
    turn_index: int,
    provider: LLMProvider,
) -> InterviewPlanState:
    """Embeds and records a question into the session plan's asked_fingerprints."""
    vectors = await provider.embed([question_text])
    embedding = vectors[0] if vectors else None

    fp = QuestionFingerprint(
        turn_index=turn_index,
        question_text=question_text,
        embedding=embedding,
    )
    plan.asked_fingerprints.append(fp)
    return plan
