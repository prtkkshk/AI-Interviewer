"""LangGraph interview-turn graph nodes.

Each node is a thin adapter: read state → call existing service/helper → write
changed state. No business logic is reimplemented. Behavior must remain equivalent
to TurnController.

Convention: every node is ``async def node(state: TurnGraphState) -> dict``
returning only changed keys (LangGraph's last-write-wins merge).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession

from app.ai.difficulty_engine import DifficultyEngine
from app.ai.provider import LLMProvider
from app.config import get_settings
from app.errors import NotFound, SessionAlreadyComplete, TurnAlreadySubmitted
from app.graph.events import emit_event
from app.graph.observability import metadata_only_node, termination_only_node
from app.graph.state import TurnGraphState
from app.models.enums import SessionStatus
from app.models.session import InterviewSession, SessionTurn
from app.schemas.difficulty import DifficultyVector
from app.schemas.internal_events import (
    FallbackEvent,
    GenerationCompleteEvent,
    GenerationFailedEvent,
    GenerationStartedEvent,
    GenerationValidatingEvent,
    TerminationFinalEvent,
    TurnCompletedEvent,
    TurnProcessingEvent,
    TurnStartedEvent,
)
from app.schemas.interview_budget import InterviewBudget
from app.schemas.planner_decision import PlannerDecision
from app.schemas.turn_analysis import TurnAnalysis
from app.schemas.turn_controller import V2TurnOutput

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_LABEL_TO_LEVEL: dict[str, int] = {
    "beginner": 1,
    "standard": 2,
    "hard": 3,
    "expert": 4,
}


def _label_to_level(label: str) -> int:
    """Map a difficulty label string to a numeric level."""
    return _LABEL_TO_LEVEL.get(label.lower().strip(), 2)


def _get_plan(session: InterviewSession):  # type: ignore[no-untyped-def]
    """Load InterviewPlanState from session state, or None."""
    if session.state and session.state.interview_plan:
        try:
            from app.schemas.interview_plan import InterviewPlanState

            return InterviewPlanState.model_validate(session.state.interview_plan)
        except Exception:
            pass
    return None


def _persist_plan(
    db: DBSession, session: InterviewSession, plan: Any
) -> None:
    """Persist updated plan back to session state, merging into existing state."""
    from app.models.session import SessionState

    state_row = db.get(SessionState, session.id)
    if state_row is not None:
        existing = dict(state_row.interview_plan or {})
        existing.update(plan.model_dump())
        state_row.interview_plan = existing


def _build_output(
    *,
    session: InterviewSession,
    turn_index: int,
    client_turn_id: str | None,
    next_question: str | None,
    next_turn_type: str | None,
    is_finished: bool,
    answered_count: int,
    max_turns: int,
    termination_reason: str | None = None,
    termination_warning: str | None = None,
    status_message: str | None = None,
) -> V2TurnOutput:
    """Assemble candidate-safe V2TurnOutput.

    No internal state leaks. Only candidate-visible information.
    Exact copy of TurnController._build_output.
    """
    if status_message is None:
        status_message = "Turn submitted"
        if is_finished:
            status_message = "Interview complete"

    session_status_message = ""
    if session.status == SessionStatus.IN_PROGRESS:
        session_status_message = f"Question {answered_count + 1}"
    elif session.status == SessionStatus.COMPLETED:
        session_status_message = "Interview complete"
    elif session.status == SessionStatus.PAUSED:
        session_status_message = "Session paused"
    elif session.status == SessionStatus.ABANDONED:
        session_status_message = "Interview ended"

    return V2TurnOutput(
        turn_accepted=True,
        client_turn_id=client_turn_id,
        turn_index=turn_index,
        session_id=session.id,
        session_status=session.status,
        session_mode=session.mode,
        session_role=session.role,
        session_depth=session.depth or "medium",
        session_difficulty_label=session.difficulty_label or "standard",
        session_modality=session.modality or "text",
        session_target_duration_minutes=session.target_duration_min or 30,
        session_current_turn_index=answered_count,
        session_total_turns_completed=answered_count,
        session_max_turns=max_turns,
        session_status_message=session_status_message,
        session_created_at=session.created_at,
        session_started_at=session.started_at,
        session_ended_at=session.ended_at,
        next_question=next_question,
        next_question_id=None,
        next_turn_type=next_turn_type,
        is_finished=is_finished,
        termination_reason=termination_reason,
        termination_warning=termination_warning,
        status_message=status_message,
    )


def _warning_message(reason: str) -> str:
    """Convert a termination reason to a candidate-safe warning message."""
    warnings = {
        "target_duration_reached": (
            "We are approaching the target duration for this session. "
            "The interview may wrap up soon."
        ),
        "evidence_sufficient": (
            "We have covered the key areas. "
            "The interview may conclude after the next question."
        ),
    }
    return warnings.get(reason, "")


# ===================================================================
# Node 1: load_validate_session
# ===================================================================


async def load_validate_session(state: TurnGraphState) -> dict:
    """Load session by (id, user_id), validate status, detect bootstrap.

    Replaces: TurnController steps 1–3 + bootstrap detection.
    Errors: raises NotFound / SessionAlreadyComplete — identical messages.
    """
    db: DBSession = state["db"]
    session_id: str = state["session_id"]
    user_id: str = state["user_id"]
    answer_text: str = state.get("answer_text", "")

    session = (
        db.query(InterviewSession)
        .filter_by(id=session_id, user_id=user_id)
        .first()
    )
    if session is None:
        raise NotFound(f"No session {session_id!r}")

    # Status validation
    finished_states = (
        SessionStatus.COMPLETED,
        SessionStatus.EVALUATING,
        SessionStatus.EVALUATED,
    )
    if session.status in finished_states:
        raise SessionAlreadyComplete(
            f"Session {session_id!r} is already finished"
        )
    if session.status == SessionStatus.PAUSED:
        raise SessionAlreadyComplete(
            f"Session {session_id!r} is paused. Resume the session before submitting turns."
        )
    if session.status == SessionStatus.ABANDONED:
        raise SessionAlreadyComplete(
            f"Session {session_id!r} was abandoned and cannot accept new turns."
        )

    # Bootstrap detection
    is_bootstrap = (not session.turns and not answer_text.strip()) or (
        len(session.turns) == 1
        and session.turns[0].index == 0
        and session.turns[0].answer_text is None
        and not answer_text.strip()
    )

    max_turns = session.safety_max_turns or 12

    return {
        "session": session,
        "is_bootstrap": is_bootstrap,
        "max_turns": max_turns,
    }


# ===================================================================
# Node 2: bootstrap_generate
# ===================================================================


@metadata_only_node("bootstrap_generate")
async def bootstrap_generate(state: TurnGraphState) -> dict:
    """Generate opening question via fast-path (single LLM call, no
    retrieval/dedup/critic).

    Replaces: _bootstrap_opening_question generation half.
    Errors: generation exception → logged, next_question=None → fallback in persist.
    """
    from app.ai.dynamic_interviewer import generate_question

    db: DBSession = state["db"]
    provider: LLMProvider = state["provider"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]

    # --- Idempotency guard ---
    existing_turn_0 = (
        db.query(SessionTurn)
        .filter_by(session_id=session_id, index=0)
        .first()
    )
    if existing_turn_0 is not None and existing_turn_0.question_text:
        return {
            "next_question": existing_turn_0.question_text,
            "next_turn_type": existing_turn_0.turn_type or "main",
            "bootstrap_returned_existing": True,
        }

    # Transition session to IN_PROGRESS and flush immediately
    now = datetime.now(UTC).replace(tzinfo=None)
    if session.status == SessionStatus.CREATED:
        session.status = SessionStatus.IN_PROGRESS
        session.started_at = now
        db.flush()

    planner_decision = PlannerDecision(
        target_dimension="opening",
        objective="Ask an engaging opening interview question for this role and mode",
        rationale="Opening question bootstrap",
    )

    # Generate the first question
    opening_question: str | None = None
    next_turn_type = "main"
    try:
        gen_output = await generate_question(
            provider=provider,
            plan=_get_plan_from_session(session, role=session.role, mode=session.mode),
            role=session.role,
            mode=session.mode,
            candidate_profile=session.profile_snapshot,
            turns=session.turns,
            retrieved_chunks=[],
            last_candidate_answer="",
            session_id=session_id,
            planner_decision=planner_decision,
            regeneration_context="",
        )
        if gen_output and gen_output.question_text.strip():
            opening_question = gen_output.question_text
            next_turn_type = gen_output.move or "main"
    except Exception:
        logger.exception(
            "Failed to generate opening question for session %s", session_id
        )

    if not opening_question:
        from app.services.fallback_bank import get_fallback_question

        opening_question = get_fallback_question(mode=session.mode, role=session.role)

    return {
        "next_question": opening_question,
        "next_turn_type": next_turn_type,
        "bootstrap_returned_existing": False,
    }


def _get_plan_from_session(
    session: InterviewSession, *, role: str, mode: str
) -> Any:
    """Load or initialize InterviewPlanState for a session."""
    from app.ai.coverage_decision import initialize_plan_for_session
    from app.schemas.interview_plan import InterviewPlanState

    plan = initialize_plan_for_session(
        role=role, mode=mode, target_turns=session.target_turns or 6
    )
    if session.state and session.state.interview_plan:
        try:
            plan = InterviewPlanState.model_validate(session.state.interview_plan)
        except Exception:
            pass
    return plan


# ===================================================================
# Node 3: bootstrap_persist
# ===================================================================


async def bootstrap_persist(state: TurnGraphState) -> dict:
    """Persist bootstrap turn 0, set session IN_PROGRESS, commit, build output.

    Replaces: persistence half of _bootstrap_opening_question.
    Errors: IntegrityError → rollback, re-read turn 0.
    """
    db: DBSession = state["db"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    user_id: str = state["user_id"]
    client_turn_id: str | None = state.get("client_turn_id")
    modality: str = state.get("modality", "text")
    next_question: str = state.get("next_question") or ""
    next_turn_type: str = state.get("next_turn_type") or "main"

    now = datetime.now(UTC).replace(tzinfo=None)
    max_turns = session.safety_max_turns or 12

    # --- Idempotency guard ---
    # If a concurrent or duplicate request already created turn 0, return it
    # immediately without generating a second opening question.
    existing_turn_0 = (
        db.query(SessionTurn)
        .filter_by(session_id=session_id, index=0)
        .first()
    )
    if existing_turn_0 is not None and existing_turn_0.question_text:
        output = _build_output(
            session=session,
            turn_index=0,
            client_turn_id=client_turn_id or existing_turn_0.client_turn_id,
            next_question=existing_turn_0.question_text,
            next_turn_type=existing_turn_0.turn_type or "main",
            is_finished=False,
            answered_count=0,
            max_turns=max_turns,
            status_message="Interview started",
        )
        return {"output": output}

    # Transition session to IN_PROGRESS and flush if not already done
    if session.status == SessionStatus.CREATED:
        session.status = SessionStatus.IN_PROGRESS
        session.started_at = now
        db.flush()

    # Create the turn record
    turn = SessionTurn(
        session_id=session_id,
        user_id=user_id,
        index=0,
        turn_type=next_turn_type,
        question_text=next_question,
        answer_text=None,
        client_turn_id=client_turn_id,
        modality=modality or session.modality or "text",
        asked_at=now,
        answered_at=None,
    )
    db.add(turn)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing_turn_0 = (
            db.query(SessionTurn)
            .filter_by(session_id=session_id, index=0)
            .first()
        )
        if existing_turn_0 is not None and existing_turn_0.question_text:
            next_question = existing_turn_0.question_text
            next_turn_type = existing_turn_0.turn_type or "main"
        # Re-read session after rollback
        session = db.get(InterviewSession, session_id) or session
    else:
        # Refresh after successful commit
        session = db.get(InterviewSession, session_id) or session

    output = _build_output(
        session=session,
        turn_index=0,
        client_turn_id=client_turn_id,
        next_question=next_question,
        next_turn_type=next_turn_type,
        is_finished=False,
        answered_count=0,
        max_turns=max_turns,
        status_message="Interview started",
    )
    return {"output": output}


# ===================================================================
# Node 4: resolve_turn
# ===================================================================


async def resolve_turn(state: TurnGraphState) -> dict:
    """Duplicate client_turn_id check, reuse pending turn or create new.

    Replaces: steps 3–4.
    Persistence: flush only (commit deferred to persist_turn).
    """
    db: DBSession = state["db"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    user_id: str = state["user_id"]
    answer_text: str = state.get("answer_text", "")
    client_turn_id: str | None = state.get("client_turn_id")
    modality: str = state.get("modality", "text")
    event_cb: Callable[..., Any] | None = state.get("event_callback")

    # Step 3: Duplicate client_turn_id check
    if client_turn_id:
        existing = (
            db.query(SessionTurn)
            .filter_by(session_id=session_id, client_turn_id=client_turn_id)
            .first()
        )
        if existing and existing.answer_text is not None:
            raise TurnAlreadySubmitted(
                f"Turn with client_turn_id {client_turn_id!r} already submitted"
            )

    # Step 4: Reuse open pending turn or create turn record
    now = datetime.now(UTC).replace(tzinfo=None)

    pending_turn = (
        db.query(SessionTurn)
        .filter_by(session_id=session_id, user_id=user_id, answer_text=None)
        .order_by(SessionTurn.index.desc())
        .first()
    )

    if pending_turn is not None:
        turn = pending_turn
        turn.answer_text = answer_text
        turn.answered_at = now
        if client_turn_id:
            turn.client_turn_id = client_turn_id
        turn.modality = modality or session.modality or "text"
        turn_index = turn.index
    else:
        max_idx_row = (
            db.query(SessionTurn.index)
            .filter_by(session_id=session_id, user_id=user_id)
            .order_by(SessionTurn.index.desc())
            .first()
        )
        next_index = (max_idx_row[0] + 1) if max_idx_row is not None else 0
        turn = SessionTurn(
            session_id=session_id,
            user_id=user_id,
            index=next_index,
            turn_type="main",
            question_text="",
            answer_text=answer_text,
            client_turn_id=client_turn_id,
            modality=modality or session.modality or "text",
            asked_at=now,
            answered_at=now,
        )
        db.add(turn)
        turn_index = next_index

    emit_event(event_cb, TurnStartedEvent(
        session_id=session_id, turn_index=turn_index,
    ))

    answered_count = sum(
        1
        for t in db.query(SessionTurn)
        .filter_by(session_id=session_id, user_id=user_id)
        .all()
        if t.answer_text
    )
    if answered_count == 0:
        answered_count = 1

    db.commit()

    return {
        "turn": turn,
        "turn_index": turn_index,
        "answered_count": answered_count,
    }


# ===================================================================
# Node 5: analyze_answer
# ===================================================================


@metadata_only_node("analyze_answer")
async def analyze_answer(state: TurnGraphState) -> dict:
    """Run TurnAnalyzer when enabled + answer >= 15 words.

    Replaces: Step 5 (analyzer half).
    Errors: any exception → analysis=None + warning log (fail-soft).
    """
    from app.services.turn_analyzer_service import run_turn_analysis

    db: DBSession = state["db"]
    provider: LLMProvider = state["provider"]
    session: InterviewSession = state["session"]
    turn: SessionTurn = state["turn"]  # type: ignore[assignment]  # guaranteed non-None after load_validate_session
    turn_index: int = state["turn_index"]
    answer_text: str = state.get("answer_text") or ""
    event_cb: Callable[..., Any] | None = state.get("event_callback")

    settings = get_settings()
    word_count = len(answer_text.split()) if answer_text.strip() else 0

    if not settings.v2_turn_analyzer_enabled or word_count < 15:
        return {"analysis": None}

    emit_event(event_cb, TurnProcessingEvent(
        session_id=session.id, turn_index=turn_index,
        status="analyzing", message="Analyzing your response...",
        progress=0.1,
    ))

    try:
        analysis = await run_turn_analysis(
            db=db,
            provider=provider,
            session=session,
            answered_turn=turn,
            persist=True,
        )
        return {"analysis": analysis}
    except Exception as err:
        logger.warning("V2 TurnAnalyzer failed for turn %s: %s", turn.id, err)
        return {"analysis": None}


# ===================================================================
# Node 6: apply_coverage
# ===================================================================


async def apply_coverage(state: TurnGraphState) -> dict:
    """Apply coverage classification from analysis to the plan.

    Replaces: Step 5 (coverage half). No-op when analysis is None.
    Errors: exceptions propagate (matching current behavior).
    """
    from app.ai.coverage_decision import apply_coverage_decision
    from app.schemas.interview_plan import (
        CoverageClassificationItem,
        CoverageClassificationResult,
    )

    db: DBSession = state["db"]
    session: InterviewSession = state["session"]
    turn_index: int = state["turn_index"]
    analysis: TurnAnalysis | None = state.get("analysis")

    if analysis is None:
        return {}

    plan = _get_plan(session)
    if plan is None:
        return {}

    cls_items = [
        CoverageClassificationItem(
            dimension_id=c.dimension_id,
            assessed_quality=c.assessed_quality,
            evidence_snippet=c.evidence_snippet,
            confidence=c.confidence,
            reasoning=c.reasoning,
        )
        for c in analysis.coverage_classifications
    ]
    cls_res = CoverageClassificationResult(
        targeted_dimensions=cls_items,
        turn_quality=analysis.overall_turn_quality or "adequate",
    )
    updated_plan = apply_coverage_decision(
        current_plan=plan,
        classification=cls_res,
        turn_index=turn_index,
    )
    _persist_plan(db, session, updated_plan)
    return {}


# ===================================================================
# Node 7: update_difficulty
# ===================================================================


async def update_difficulty(state: TurnGraphState) -> dict:
    """Run DifficultyEngine calibration when enabled + analysis present.

    Replaces: Step 5b.
    Errors: caught → preserve previous difficulty (current behavior).
    """

    db: DBSession = state["db"]
    session: InterviewSession = state["session"]
    analysis: TurnAnalysis | None = state.get("analysis")

    settings = get_settings()
    if not settings.v2_difficulty_enabled or analysis is None:
        return {}

    try:
        current_vector = None
        if session.difficulty_vector:
            try:
                current_vector = DifficultyVector.model_validate(
                    session.difficulty_vector
                )
            except Exception:
                pass

        if current_vector is None:
            start_level = _label_to_level(
                session.difficulty_label or "standard"
            )
            current_vector = DifficultyEngine.calibrate_starting_difficulty(
                start_level, mode=session.mode
            )

        consecutive_strong = 0
        consecutive_weak = 0
        turns_since_change = 5
        plan = _get_plan(session)
        if plan is not None:
            consecutive_strong = plan.consecutive_strong_turns
            consecutive_weak = plan.consecutive_weak_turns
            turns_since_change = max(
                1,
                plan.total_turns_covered
                - plan.consecutive_strong_turns
                - plan.consecutive_weak_turns,
            )

        new_vector = DifficultyEngine.adapt_difficulty(
            current_vector=current_vector,
            analysis=analysis,
            mode=session.mode,
            consecutive_strong=consecutive_strong,
            consecutive_weak=consecutive_weak,
            turns_since_level_change=turns_since_change,
        )

        session.difficulty_label = new_vector.level_label.lower()
        session.difficulty_vector = new_vector.model_dump(mode="json")

        if plan is not None:
            plan.difficulty_level = new_vector.overall_level
            _persist_plan(db, session, plan)

        logger.info(
            "DifficultyEngine session=%s level=%d (%s)",
            session.id,
            new_vector.overall_level,
            new_vector.level_label,
        )
    except Exception as err:
        logger.warning(
            "DifficultyEngine failed for session %s: %s", session.id, err
        )
    return {}


# ===================================================================
# Node 8: update_budget
# ===================================================================


async def update_budget(state: TurnGraphState) -> dict:
    """Recompute budget and detect candidate end.

    Replaces: Steps 5c + 6.
    Errors: fallback budget on exception.
    """
    db: DBSession = state["db"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    user_id: str = state["user_id"]
    answer_text: str = state.get("answer_text", "")
    turn_index: int = state["turn_index"]

    settings = get_settings()

    # Recompute answered_count_after (same as TurnController)
    answered_count_after = sum(
        1
        for t in db.query(SessionTurn)
        .filter_by(session_id=session_id, user_id=user_id)
        .all()
        if t.answer_text
    )
    if answered_count_after == 0:
        answered_count_after = 1

    # Update budget
    from app.services.budget_service import update_budget_after_turn

    try:
        updated_budget = update_budget_after_turn(
            db=db, session=session, answered_count=answered_count_after,
        )
    except Exception as err:
        logger.warning(
            "Runtime budget update failed for session %s: %s", session.id, err
        )
        from app.schemas.interview_budget import create_budget

        updated_budget = create_budget(
            session.depth if session.depth else "medium"  # type: ignore[arg-type]
        )
        updated_budget.elapsed_turns = answered_count_after
        if session.started_at:
            now = datetime.now(UTC).replace(tzinfo=None)
            elapsed = now - session.started_at
            updated_budget.elapsed_minutes = max(0.0, elapsed.total_seconds() / 60.0)
        if session.safety_max_turns is not None:
            updated_budget.safety_max_turns = session.safety_max_turns

    # Candidate end detection
    user_requested_end = False
    if settings.v2_termination_enabled:
        from app.ai.termination_engine import detect_candidate_end

        user_requested_end = detect_candidate_end(answer_text)
        if user_requested_end:
            logger.info(
                "Candidate end detected for session %s at turn %d",
                session_id,
                turn_index,
            )

    # Update answered_count after budget
    new_answered_count = sum(
        1
        for t in db.query(SessionTurn)
        .filter_by(session_id=session_id, user_id=user_id)
        .all()
        if t.answer_text
    )
    if new_answered_count == 0:
        new_answered_count = 1

    return {
        "budget": updated_budget,
        "user_requested_end": user_requested_end,
        "answered_count": new_answered_count,
    }


# ===================================================================
# Node 9: plan_next
# ===================================================================


@metadata_only_node("plan_next")
async def plan_next(state: TurnGraphState) -> dict:
    """Run InterviewPlanner when enabled + analysis + not user-ended.

    Replaces: Step 7.
    Errors: → planner_decision=None, continue.
    """
    from app.services.planner_service import run_planner

    db: DBSession = state["db"]
    provider: LLMProvider = state["provider"]
    session: InterviewSession = state["session"]
    turn: SessionTurn = state["turn"]  # type: ignore[assignment]  # guaranteed non-None after load_validate_session
    analysis: TurnAnalysis | None = state.get("analysis")
    user_requested_end: bool = state.get("user_requested_end") or False
    turn_index: int = state["turn_index"]
    event_cb: Callable[..., Any] | None = state.get("event_callback")

    settings = get_settings()
    if not settings.v2_planner_enabled or analysis is None or user_requested_end:
        return {"planner_decision": None}

    emit_event(event_cb, TurnProcessingEvent(
        session_id=session.id, turn_index=turn_index,
        status="planning", message="Planning next question...",
        progress=0.3,
    ))

    try:
        planner_decision = await run_planner(
            db=db,
            provider=provider,
            session=session,
            answered_turn=turn,
            analysis=analysis,
            persist=True,
        )
        return {"planner_decision": planner_decision}
    except Exception as err:
        logger.warning("V2 InterviewPlanner failed for turn %s: %s", turn.id, err)
        return {"planner_decision": None}


# ===================================================================
# Node 10: check_termination
# ===================================================================


@termination_only_node("check_termination")
async def check_termination(state: TurnGraphState) -> dict:
    """Evaluate termination conditions.

    Replaces: Step 8. Sets is_finished, termination_reason, termination_warning.
    """
    from app.ai.termination_engine import check_termination as _check_termination

    session: InterviewSession = state["session"]
    answered_count: int = state.get("answered_count") or 1
    analysis: TurnAnalysis | None = state.get("analysis")
    user_requested_end: bool = state.get("user_requested_end") or False
    budget: InterviewBudget | None = state.get("budget")
    max_turns: int = state.get("max_turns") or 12

    settings = get_settings()

    termination_decision = None
    if settings.v2_termination_enabled:
        termination_decision = _check_termination(
            session_id=session.id,
            depth=session.depth or "medium",
            elapsed_turns=answered_count + 1,
            started_at=session.started_at,
            paused_seconds=session.paused_seconds or 0,
            safety_max_turns=session.safety_max_turns,
            plan=_get_plan(session),
            analysis_quality=(
                analysis.overall_turn_quality if analysis is not None else None
            ),
            user_requested_end=user_requested_end,
            cost_cap_reached=(
                session.total_cost_usd >= settings.v2_session_cost_cap_usd
                if settings.v2_session_cost_cap_usd > 0
                else False
            ),
            budget=budget,
        )

    # Determine termination
    termination_warning = None
    if termination_decision is not None:
        is_finished = termination_decision.should_terminate
        termination_reason = (
            termination_decision.reason.value
            if termination_decision.reason and hasattr(termination_decision.reason, "value")
            else termination_decision.reason
        )
        if (
            not is_finished
            and termination_decision.reason is not None
            and termination_decision.authority == "advisory"
        ):
            reason_val = (
                termination_decision.reason.value
                if hasattr(termination_decision.reason, "value")
                else termination_decision.reason
            )
            termination_warning = _warning_message(reason_val)
    else:
        is_finished = answered_count >= max_turns
        termination_reason = "safety_turn_budget" if is_finished else None

    return {
        "termination_decision": termination_decision,
        "is_finished": is_finished,
        "termination_reason": termination_reason,
        "termination_warning": termination_warning,
    }


# ===================================================================
# Node 11: finalize_termination
# ===================================================================


async def finalize_termination(state: TurnGraphState) -> dict:
    """Set session COMPLETED, emit TerminationFinalEvent.

    Replaces: the "if is_finished" block in Step 8.
    """
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    turn_index: int = state["turn_index"]
    answered_count: int = state.get("answered_count", 1)
    termination_reason: str | None = state.get("termination_reason")
    event_cb: Callable[..., Any] | None = state.get("event_callback")

    session.status = SessionStatus.COMPLETED
    session.ended_at = datetime.now(UTC).replace(tzinfo=None)
    session.termination_reason = termination_reason

    emit_event(event_cb, TerminationFinalEvent(
        session_id=session_id,
        turn_index=turn_index,
        reason=termination_reason or "session_complete",
        final_turn_index=turn_index,
        total_turns=answered_count,
        termination_summary="Interview complete",
    ))
    return {}


# ===================================================================
# Node 12: build_generation_context
# ===================================================================


@metadata_only_node("build_generation_context")
async def build_generation_context(state: TurnGraphState) -> dict:
    """Set up generation context: plan reconstruction, retrieval, fingerprints.

    Replaces: context-setup block of _call_generation.
    Does NOT fetch hidden root cause (moved into validate_question).
    Errors: context-setup exception → generation_failed=True.
    """
    from app.ai.coverage_decision import initialize_plan_for_session
    from app.schemas.interview_plan import InterviewPlanState, QuestionFingerprint
    from app.services.retrieval_service import RetrievalService

    db: DBSession = state["db"]
    provider: LLMProvider = state["provider"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    answer_text: str = state.get("answer_text", "")
    event_cb: Callable[..., Any] | None = state.get("event_callback")
    turn_index: int = state["turn_index"]

    current_turn_index = turn_index + 1

    try:
        # Reconstruct InterviewPlanState
        current_plan = initialize_plan_for_session(
            role=session.role,
            mode=session.mode,
            target_turns=session.target_turns or 6,
        )
        if session.state and session.state.interview_plan:
            try:
                current_plan = InterviewPlanState.model_validate(
                    session.state.interview_plan
                )
            except Exception:
                pass

        # Backfill fingerprints from turns
        existing_fp_turns = {fp.turn_index for fp in current_plan.asked_fingerprints}
        for t in session.turns:
            if t.question_text and t.index not in existing_fp_turns:
                current_plan.asked_fingerprints.append(
                    QuestionFingerprint(
                        turn_index=t.index,
                        question_text=t.question_text,
                    )
                )

        # Retrieve corpus guidance
        if not answer_text.strip():
            retrieved_chunks: list[Any] = []
        else:
            retrieved_chunks = await RetrievalService.query(
                db=db,
                provider=provider,
                query_text=answer_text,
                role=session.role,
                k=3,
            )

        asked_questions = _extract_asked_questions(session.turns)

        # Emit the same event as TurnController step 9 for SSE parity.
        # Legacy emits TurnProcessingEvent(status="generating", progress=0.5)
        emit_event(event_cb, TurnProcessingEvent(
            session_id=session_id, turn_index=current_turn_index,
            status="generating", message="Generating next question...",
            progress=0.5,
        ))

        return {
            "plan": current_plan,
            "retrieved_chunks": retrieved_chunks,
            "asked_questions": asked_questions,
            "attempt": 1,
            "regeneration_context": "",
            "next_turn_index": current_turn_index,
            "generation_failed": False,
        }
    except Exception as err:
        logger.warning(
            "V2 generation context setup failed for turn %s: %s",
            state["turn"].id if state.get("turn") else "bootstrap",  # type: ignore[union-attr]
            err,
        )
        return {
            "generation_failed": True,
            "attempt": 3,
            "next_turn_index": current_turn_index,
        }


def _extract_asked_questions(turns: list[Any]) -> list[str]:
    """Extract asked question texts from turn records."""
    asked = [
        getattr(t, "question_text", "")
        if hasattr(t, "question_text")
        else (t.get("question_text", "") if isinstance(t, dict) else "")
        for t in turns
    ]
    return [q for q in asked if q]


# ===================================================================
# Node 13: generate_question
# ===================================================================


@metadata_only_node("generate_question")
async def generate_question(state: TurnGraphState) -> dict:
    """Single LLM generation call.

    Replaces: the generation call within _call_generation.
    Emits GenerationStartedEvent to match legacy TurnController event sequence.
    Errors: exception → generation_failed=True.
    """
    from app.ai.dynamic_interviewer import generate_question as _generate_question

    provider: LLMProvider = state["provider"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    answer_text: str = state.get("answer_text", "")
    plan: Any = state.get("plan")
    retrieved_chunks: list[Any] = state.get("retrieved_chunks", [])
    planner_decision: PlannerDecision | None = state.get("planner_decision")
    regeneration_context: str = state.get("regeneration_context", "")
    turn: SessionTurn | None = state.get("turn")
    event_cb: Callable[..., Any] | None = state.get("event_callback")
    next_turn_index: int = state.get("next_turn_index", 0)

    # Emit GenerationStartedEvent to match legacy TurnController event sequence.
    # Legacy emits this inside _call_generation's regeneration loop.
    emit_event(event_cb, GenerationStartedEvent(
        session_id=session_id, turn_index=next_turn_index,
    ))

    try:
        gen_output = await _generate_question(
            provider=provider,
            plan=plan,
            role=session.role,
            mode=session.mode,
            candidate_profile=session.profile_snapshot,
            turns=session.turns,
            retrieved_chunks=retrieved_chunks,
            last_candidate_answer=answer_text,
            session_id=session_id,
            planner_decision=planner_decision,
            regeneration_context=regeneration_context,
        )
        proposed_q = gen_output.question_text.strip()
        if not proposed_q:
            return {"generation_failed": True}
        return {
            "proposed_question": proposed_q,
            "proposed_move": gen_output.move or "main",
            "generation_failed": False,
        }
    except Exception as gen_err:
        logger.warning(
            "V2 generation failed on attempt %d for turn %s: %s",
            state.get("attempt", 1),
            turn.id if turn is not None else "bootstrap",
            gen_err,
        )
        return {"generation_failed": True}


# ===================================================================
# Node 14: validate_question
# ===================================================================


@metadata_only_node("validate_question")
async def validate_question(state: TurnGraphState) -> dict:
    """Dedup + critic validation. Heuristics run before LLM critic.

    Fetches hidden_root_cause locally (never in state) for leak detection.
    Critic system failure → accept (verdict="pass").
    Duplicate → synthetic regenerate verdict (no LLM).
    """
    from app.ai.critic import run_critic_pass
    from app.ai.dynamic_interviewer import CRITIC_EVENT_LOG
    from app.schemas.critic import CriticEvent, CriticResult
    from app.services.dedup_service import check_question_duplicate

    provider: LLMProvider = state["provider"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    plan: Any = state.get("plan")
    role: str = session.role
    mode: str = session.mode
    asked_questions: list[str] = state.get("asked_questions", [])
    next_turn_index: int = state.get("next_turn_index", 0)
    proposed_question: str = state.get("proposed_question", "")
    attempt: int = state.get("attempt", 1)
    planner_decision: PlannerDecision | None = state.get("planner_decision")
    event_cb: Callable[..., Any] | None = state.get("event_callback")

    # Fetch hidden root cause locally — never stored in state
    hidden_root_cause = None
    if mode == "metrics" and session.state and session.state.scenario_state:
        from app.services.scenario_service import get_scenario

        scenario_id = session.state.scenario_state.get("scenario_id")
        if scenario_id:
            scenario = get_scenario(state["db"], scenario_id, role)
            if scenario:
                hidden_root_cause = scenario.hidden_root_cause

    # 1. Dedup check
    is_dup = False
    matched_fp = None
    try:
        is_dup, _dup_score, matched_fp = await check_question_duplicate(
            proposed_question, plan.asked_fingerprints, provider
        )
    except Exception as dedup_err:
        logger.warning(
            "Dedup check failed on attempt %d: %s", attempt, dedup_err
        )

    if is_dup and matched_fp:
        critic_res = CriticResult(
            on_topic=True,
            repeats_prior_question=True,
            leaks_hidden_scenario_info=False,
            appropriate_difficulty=True,
            demeaning_or_unfair=False,
            objection=(
                f"Question is a duplicate of turn {matched_fp.turn_index}: "
                f"'{matched_fp.question_text[:50]}...'"
            ),
            verdict="regenerate",
        )
    else:
        # 2. Critic validation (includes deterministic heuristic pre-checks)
        critic_res = CriticResult(
            on_topic=True,
            repeats_prior_question=False,
            leaks_hidden_scenario_info=False,
            appropriate_difficulty=True,
            demeaning_or_unfair=False,
            verdict="pass",
        )  # default for critic failure path
        try:
            critic_res = await run_critic_pass(
                provider=provider,
                proposed_question=proposed_question,
                plan=plan,
                role=role,
                mode=mode,
                asked_questions=asked_questions,
                hidden_root_cause=hidden_root_cause,
                session_id=session_id,
                planner_decision=planner_decision,
            )
        except Exception as critic_err:
            logger.warning(
                "V2 Critic failed on attempt %d for turn %s: %s",
                attempt,
                state["turn"].id if state.get("turn") else "bootstrap",  # type: ignore[union-attr]
                critic_err,
            )
            # Critic system failure → accept generation as safe
            event = CriticEvent(
                session_id=session_id,
                turn_index=next_turn_index,
                attempt=attempt,
                verdict="pass",
                objection=f"Critic system failure: {critic_err}",
                proposed_question=proposed_question,
                move=state.get("proposed_move", "main"),
                targets_dimension="general",
            )
            CRITIC_EVENT_LOG.append(event)
            logger.info(
                "Critic failure → accepting turn %d attempt %d: '%s'",
                next_turn_index,
                attempt,
                proposed_question[:60],
            )
            return {"critic_result": critic_res, "validation_status": "pass"}

    # Record critic event
    event = CriticEvent(
        session_id=session_id,
        turn_index=next_turn_index,
        attempt=attempt,
        verdict=critic_res.verdict,
        objection=critic_res.objection,
        proposed_question=proposed_question,
        move=state.get("proposed_move", "main"),
        targets_dimension="general",
    )
    CRITIC_EVENT_LOG.append(event)

    # Emit validation event
    emit_event(event_cb, GenerationValidatingEvent(
        session_id=session_id,
        turn_index=next_turn_index,
        attempt=attempt,
        proposed_question=proposed_question,
    ))

    if critic_res.verdict == "pass":
        return {"critic_result": critic_res, "validation_status": "pass"}
    elif critic_res.verdict == "regenerate":
        return {"critic_result": critic_res, "validation_status": "regenerate"}
    else:
        return {"critic_result": critic_res, "validation_status": "fallback"}


# ===================================================================
# Node 15: record_fingerprint
# ===================================================================


async def record_fingerprint(state: TurnGraphState) -> dict:
    """Record asked question fingerprint + emit GenerationCompleteEvent.

    Replaces: the pass-path in _call_generation after critic passes.
    """
    from app.services.dedup_service import record_asked_question

    db: DBSession = state["db"]
    provider: LLMProvider = state["provider"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    plan: Any = state.get("plan")
    next_turn_index: int = state.get("next_turn_index", 0)
    proposed_question: str = state.get("proposed_question", "")
    proposed_move: str = state.get("proposed_move", "main")
    attempt: int = state.get("attempt", 1)
    gen_start_time: float = state.get("gen_start_time", 0.0)
    event_cb: Callable[..., Any] | None = state.get("event_callback")

    logger.info(
        "V2 Critic PASSED turn %d (attempt %d): '%s'",
        next_turn_index,
        attempt,
        proposed_question[:60],
    )

    generation_latency_ms = int((time.perf_counter() - gen_start_time) * 1000)
    emit_event(event_cb, GenerationCompleteEvent(
        session_id=session_id,
        turn_index=next_turn_index,
        question_text=proposed_question,
        turn_type=proposed_move,
        targets_dimension="general",
        generation_latency_ms=generation_latency_ms,
        critic_latency_ms=0,
        was_regenerated=attempt > 1,
        regeneration_attempts=attempt - 1,
    ))

    try:
        plan = await record_asked_question(
            plan=plan,
            question_text=proposed_question,
            turn_index=next_turn_index,
            provider=provider,
        )
        _persist_plan(db, session, plan)
    except Exception as rec_err:
        logger.warning(
            "Failed to record asked question fingerprint: %s", rec_err
        )

    return {
        "plan": plan,
        "next_question": proposed_question,
        "next_turn_type": proposed_move,
    }


# ===================================================================
# Node 16: fallback_question
# ===================================================================


async def fallback_question(state: TurnGraphState) -> dict:
    """Select fallback question from bank, emit events.

    Replaces: fallback block in _call_generation.
    """
    from app.ai.dynamic_interviewer import CRITIC_EVENT_LOG
    from app.schemas.critic import CriticEvent
    from app.schemas.interview_plan import CoverageStatus
    from app.services.dedup_service import record_asked_question
    from app.services.fallback_bank import get_fallback_question

    db: DBSession = state["db"]
    provider: LLMProvider = state["provider"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    plan: Any = state.get("plan")
    next_turn_index: int = state.get("next_turn_index", 0)
    attempt: int = state.get("attempt", 1)
    asked_questions: list[str] = state.get("asked_questions", [])
    event_cb: Callable[..., Any] | None = state.get("event_callback")

    # Emit GenerationFailedEvent BEFORE choosing the question (preserve order)
    emit_event(event_cb, GenerationFailedEvent(
        session_id=session_id, turn_index=next_turn_index,
    ))

    # Pick weak dimension target
    target_dim = (
        weak[0]
        if (
            weak := [
                d
                for d, c in plan.coverage.items()
                if c.status == CoverageStatus.PROBED_WEAK
            ]
        )
        else None
    )

    try:
        fallback_q = get_fallback_question(
            session.role, session.mode, target_dim, asked_questions
        )
    except Exception as fb_err:
        logger.error("Fallback question failed: %s", fb_err)
        fallback_q = "How would you evaluate the core tradeoffs in this proposed direction?"

    # Record critic event
    fallback_event = CriticEvent(
        session_id=session_id,
        turn_index=next_turn_index,
        attempt=attempt,
        verdict="fallback",
        objection="Max regenerate retries exceeded without critic pass.",
        proposed_question=fallback_q,
        move="fallback",
        targets_dimension=target_dim or "general",
    )
    CRITIC_EVENT_LOG.append(fallback_event)
    logger.warning(
        "V2 generation fallback activated for turn %d: '%s'",
        next_turn_index,
        fallback_q[:60],
    )

    emit_event(event_cb, FallbackEvent(
        session_id=session_id,
        turn_index=next_turn_index,
        question_text=fallback_q,
        fallback_reason="Max regenerate retries exceeded",
        target_dimension=target_dim,
    ))

    try:
        plan = await record_asked_question(
            plan=plan,
            question_text=fallback_q,
            turn_index=next_turn_index,
            provider=provider,
        )
        _persist_plan(db, session, plan)
    except Exception as rec_err:
        logger.warning("Failed to record fallback fingerprint: %s", rec_err)

    return {
        "plan": plan,
        "next_question": fallback_q,
        "next_turn_type": "fallback",
    }


# ===================================================================
# Node 17: persist_next_question
# ===================================================================


async def persist_next_question(state: TurnGraphState) -> dict:
    """Upsert pending SessionTurn for the next question.

    Replaces: Step 9b.
    """
    db: DBSession = state["db"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    user_id: str = state["user_id"]
    turn_index: int = state["turn_index"]
    next_turn_index: int = state.get("next_turn_index", turn_index + 1)
    next_question: str | None = state.get("next_question")
    next_turn_type: str = state.get("next_turn_type", "main")
    modality: str = state.get("modality", "text")
    planner_decision: PlannerDecision | None = state.get("planner_decision")
    turn: SessionTurn | None = state.get("turn")
    started_at: float = state.get("started_at", time.perf_counter())

    if not next_question:
        return {}

    # Upsert pending next question
    existing_next = (
        db.query(SessionTurn)
        .filter_by(session_id=session_id, index=next_turn_index)
        .first()
    )
    if existing_next is None:
        next_turn = SessionTurn(
            session_id=session_id,
            user_id=user_id,
            index=next_turn_index,
            turn_type=next_turn_type or "main",
            question_text=next_question,
            answer_text=None,
            modality=modality or session.modality or "text",
            asked_at=datetime.now(UTC).replace(tzinfo=None),
            answered_at=None,
        )
        db.add(next_turn)
    else:
        existing_next.question_text = next_question
        existing_next.turn_type = next_turn_type or "main"

    # Set turn metadata (matching TurnController Step 10 pre-commit block)
    if turn is not None:
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        turn.total_latency_ms = elapsed_ms
        turn.turn_status = "completed"
        if planner_decision is not None:
            td = getattr(planner_decision, "target_dimension", None)
            if isinstance(td, str):
                turn.target_dimension = td
            obj = getattr(planner_decision, "objective", None)
            if isinstance(obj, str):
                turn.objective = obj
            if isinstance(next_turn_type, str):
                turn.move_type = next_turn_type

    return {}


# ===================================================================
# Node 18: persist_turn
# ===================================================================


async def persist_turn(state: TurnGraphState) -> dict:
    """Commit, refresh session, recount, emit TurnCompletedEvent, build output.

    Replaces: Step 10 + 11.
    """
    db: DBSession = state["db"]
    session: InterviewSession = state["session"]
    session_id: str = state["session_id"]
    turn_index: int = state["turn_index"]
    client_turn_id: str | None = state.get("client_turn_id")
    next_question: str | None = state.get("next_question")
    next_turn_type: str | None = state.get("next_turn_type", "main")
    is_finished: bool = state.get("is_finished", False)
    max_turns: int = state.get("max_turns", 12)
    termination_reason: str | None = state.get("termination_reason")
    termination_warning: str | None = state.get("termination_warning")
    answer_text: str = state.get("answer_text", "")
    event_cb: Callable[..., Any] | None = state.get("event_callback")
    started_at: float = state.get("started_at", time.perf_counter())
    turn: SessionTurn | None = state.get("turn")

    # Handle case where no turn exists (shouldn't happen in normal flow)
    if turn is None and not state.get("is_bootstrap", False):
        # Safety: should not happen
        logger.error("persist_turn called with no turn for session %s", session_id)
        output = _build_output(
            session=session,
            turn_index=turn_index,
            client_turn_id=client_turn_id,
            next_question=next_question,
            next_turn_type=next_turn_type,
            is_finished=is_finished,
            answered_count=0,
            max_turns=max_turns,
            termination_reason=termination_reason,
            termination_warning=termination_warning,
        )
        return {"output": output}

    if turn is not None:
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        turn.total_latency_ms = elapsed_ms
        turn.turn_status = "completed"

    # Sync session.total_cost_usd with accumulated cost from this turn
    from app.ai.provider import get_session_accumulated_cost
    acc_cost = get_session_accumulated_cost(session_id)
    if acc_cost > (session.total_cost_usd or 0.0):
        session.total_cost_usd = acc_cost

    # Step 10: Persist
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        logger.warning(
            "IntegrityError committing turn for session %s", session_id
        )
    db.refresh(session)

    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
    logger.info(
        "GraphTurnController turn_index=%d elapsed_ms=%d is_finished=%s reason=%s",
        turn_index,
        elapsed_ms,
        is_finished,
        termination_reason,
    )

    # Recount after refresh
    final_answered = sum(1 for t in session.turns if t.answer_text)

    # Emit completion event
    emit_event(event_cb, TurnCompletedEvent(
        session_id=session_id,
        turn_index=turn_index,
        question_text=next_question or "",
        answer_text=answer_text,
        turn_type=next_turn_type or "main",
    ))

    # Step 11: Assemble output
    output = _build_output(
        session=session,
        turn_index=turn_index,
        client_turn_id=client_turn_id,
        next_question=next_question,
        next_turn_type=next_turn_type,
        is_finished=is_finished,
        answered_count=final_answered,
        max_turns=max_turns,
        termination_reason=termination_reason,
        termination_warning=termination_warning,
    )
    return {"output": output}
