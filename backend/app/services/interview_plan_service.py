"""High-level service managing InterviewPlanState across session turns."""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.ai.coverage_classifier import classify_turn_coverage
from app.ai.coverage_decision import apply_coverage_decision, initialize_plan_for_session
from app.ai.provider import LLMProvider
from app.models.session import InterviewSession
from app.schemas.interview_plan import InterviewPlanState
from app.services.dedup_service import record_asked_question
from app.services.summary_service import (
    DEFAULT_RAW_TURN_TOKEN_BUDGET,
    regenerate_rolling_summary,
    should_regenerate_summary,
)

logger = logging.getLogger(__name__)


def get_or_create_plan(session: InterviewSession, db: Session | None = None) -> InterviewPlanState:
    """Retrieves existing InterviewPlanState from session.state, or initializes a new one."""
    if session.state and session.state.interview_plan:
        try:
            return InterviewPlanState.model_validate(session.state.interview_plan)
        except Exception as e:
            logger.warning(
                "Failed to validate existing interview_plan in session %s: %s. Re-initializing.",
                session.id,
                e,
            )

    plan = initialize_plan_for_session(
        role=session.role,
        mode=session.mode,
        target_turns=session.target_turns or 5,
    )

    if session.state:
        session.state.interview_plan = plan.model_dump()
        if db:
            db.commit()

    return plan


async def process_turn_and_update_plan(
    session: InterviewSession,
    turn_index: int,
    question_text: str,
    answer_text: str,
    provider: LLMProvider,
    db: Session | None = None,
    token_budget: int = DEFAULT_RAW_TURN_TOKEN_BUDGET,
) -> InterviewPlanState:
    """Performs per-turn mental model update:

    1. Classifies answer coverage via cheap model call.
    2. Applies deterministic coverage update via pure function.
    3. Checks token budget and updates rolling summary if exceeded.
    4. Records asked question fingerprint for dedup.
    5. Saves updated plan to session_state.interview_plan.
    """
    plan = get_or_create_plan(session, db)

    # 1. Classify answer coverage
    classification = await classify_turn_coverage(
        provider=provider,
        plan=plan,
        question=question_text,
        answer=answer_text,
        role=session.role,
        mode=session.mode,
        session_id=session.id,
    )

    # 2. Pure decision logic
    updated_plan = apply_coverage_decision(
        current_plan=plan,
        classification=classification,
        turn_index=turn_index,
    )

    # 3. Check token budget for rolling summary
    if should_regenerate_summary(session.turns, token_budget=token_budget):
        logger.info(
            "Raw turn token budget exceeded for session %s. Regenerating rolling summary.",
            session.id,
        )
        new_summary = await regenerate_rolling_summary(
            provider=provider,
            existing_summary=updated_plan.rolling_summary,
            turns_to_fold=session.turns,
            role=session.role,
            mode=session.mode,
            session_id=session.id,
        )
        updated_plan.rolling_summary = new_summary

    # 4. Record question fingerprint
    updated_plan = await record_asked_question(
        plan=updated_plan,
        question_text=question_text,
        turn_index=turn_index,
        provider=provider,
    )

    # 5. Persist to DB
    if session.state:
        session.state.interview_plan = updated_plan.model_dump()
        if db:
            db.commit()

    return updated_plan
