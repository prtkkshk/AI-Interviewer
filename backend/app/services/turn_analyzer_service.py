"""TurnAnalyzer service layer.

High-level service that:
1. Builds TurnAnalysisInput from session context.
2. Calls the TurnAnalyzer.
3. Persists the TurnAnalysis to the database.
4. Returns the result for downstream consumers (planner, V2 API).

Framework-free by rule: no FastAPI imports here.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.orm import Session as DBSession

from app.ai.provider import LLMProvider
from app.ai.turn_analyzer import analyze_turn_with_fast_path
from app.db import utcnow
from app.models.enums import Mode
from app.models.session import InterviewSession, SessionTurn
from app.models.session import TurnAnalysis as TurnAnalysisModel
from app.schemas.turn_analysis import TurnAnalysis, TurnAnalysisInput

logger = logging.getLogger(__name__)


def build_analysis_input(
    session: InterviewSession,
    answered_turn: SessionTurn,
    *,
    current_coverage: dict[str, Any] | None = None,
    prior_turns: list[dict[str, Any]] | None = None,
) -> TurnAnalysisInput:
    """Build a TurnAnalysisInput from session and turn context.

    This extracts only what the analyzer needs — no hidden state, no
    pushback state, no scenario root cause, no evaluator context.
    """
    # Build coverage from the interview plan if available
    if current_coverage is None:
        current_coverage = {}
        if session.state and session.state.interview_plan:
            try:
                from app.schemas.interview_plan import InterviewPlanState

                plan = InterviewPlanState.model_validate(session.state.interview_plan)
                current_coverage = {
                    dim_id: {
                        "status": cov.status.value if hasattr(cov.status, "value") else str(cov.status),
                        "turns": cov.turns,
                    }
                    for dim_id, cov in plan.coverage.items()
                }
            except Exception:
                pass  # If plan can't be parsed, use empty coverage

    # Build prior turns from session history
    if prior_turns is None:
        prior_turns = []
        for t in session.turns:
            if t.answer_text is not None and t.index < answered_turn.index:
                prior_turns.append({
                    "index": t.index,
                    "question_text": t.question_text,
                    "answer_text": t.answer_text,
                    "turn_type": t.turn_type,
                })

    return TurnAnalysisInput(
        session_id=session.id,
        turn_index=answered_turn.index,
        question_text=answered_turn.question_text,
        answer_text=answered_turn.answer_text or "",
        current_coverage=current_coverage,
        role=session.role,
        mode=Mode(session.mode),
        prior_turns=prior_turns,
        candidate_profile=session.profile_snapshot,
    )


def persist_turn_analysis(
    db: DBSession,
    session: InterviewSession,
    turn: SessionTurn,
    analysis: TurnAnalysis,
) -> TurnAnalysisModel:
    """Persist a TurnAnalysis to the database.

    Uses the existing turn_analysis table (Phase 1.2). No new migration needed.
    """
    model = TurnAnalysisModel(
        session_id=session.id,
        user_id=session.user_id,
        turn_id=turn.id,
        turn_index=analysis.turn_index,
        coverage_classifications=[item.model_dump() for item in analysis.coverage_classifications],
        overall_turn_quality=analysis.overall_turn_quality,
        strength_signals=[item.model_dump() for item in analysis.strength_signals],
        weakness_signals=[item.model_dump() for item in analysis.weakness_signals],
        uncertainty_signals=[item.model_dump() for item in analysis.uncertainty_signals],
        contradiction_flags=[item.model_dump() for item in analysis.contradiction_flags],
        emergent_targets=[item.model_dump() for item in analysis.emergent_targets],
        mode_specific_signals=analysis.mode_specific_signals,
        difficulty_snapshot=analysis.difficulty_snapshot,
        analyzer_model=analysis.analyzer_model,
        analyzer_prompt_version=analysis.analyzer_prompt_version,
        latency_ms=analysis.latency_ms,
        analyzed_at=utcnow(),
    )
    db.add(model)
    return model


async def run_turn_analysis(
    db: DBSession,
    provider: LLMProvider,
    session: InterviewSession,
    answered_turn: SessionTurn,
    *,
    persist: bool = True,
) -> TurnAnalysis:
    """Run the full TurnAnalyzer pipeline for a completed turn.

    1. Build input from session context.
    2. Run analysis (with fast-path).
    3. Optionally persist to DB.
    4. Return the TurnAnalysis.

    This is the main integration point for both V1 and V2 paths.
    """
    input_data = build_analysis_input(session, answered_turn)

    analysis = await analyze_turn_with_fast_path(
        provider,
        input_data,
        session_id=session.id,
    )

    if persist:
        try:
            persist_turn_analysis(db, session, answered_turn, analysis)
        except Exception as persist_err:
            logger.warning(
                "Failed to persist TurnAnalysis for turn %s: %s",
                answered_turn.id,
                persist_err,
            )

    return analysis
