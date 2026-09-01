"""Interview session logic.

Framework-free by rule: no FastAPI imports here, and ``user_id`` is always an explicit
parameter so isolation is designed in before auth exists (.agents/rules/coding-standards.md).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.interviewer import (
    InterviewState,
    NextTurn,
    QAPair,
    generate_follow_up,
    is_thin,
)
from app.ai.provider import LLMProvider, active_session_id
from app.ai.sanitize import scan_for_injection
from app.config import get_settings
from app.db import utcnow
from app.errors import NotFound, SessionAlreadyComplete
from app.models import InterviewSession, SessionState, SessionTurn
from app.models.enums import Mode, SessionStatus, TurnType
from app.models.evaluation import GuardrailFlag
from app.services.question_service import select_next_question

logger = logging.getLogger(__name__)

MIN_TURNS = 5
MAX_TURNS = 8


@dataclass(slots=True)
class TurnResult:
    session: InterviewSession
    turn: SessionTurn | None
    finished: bool


def _get_session(db: Session, session_id: str, user_id: str) -> InterviewSession:
    session = db.scalar(
        select(InterviewSession).where(
            InterviewSession.id == session_id,
            InterviewSession.user_id == user_id,  # isolation: never trust the path alone
        )
    )
    if session is None:
        raise NotFound(f"No session {session_id!r}")
    return session


def build_state(db: Session, session: InterviewSession) -> InterviewState:
    """Assemble hidden interviewer state. Nothing here may reach the evaluator."""
    state_row = db.get(SessionState, session.id)
    return InterviewState(
        session_id=session.id,
        role=session.role,
        mode=session.mode,
        target_turns=session.target_turns,
        history=[
            QAPair(question=t.question_text, answer=t.answer_text, turn_type=t.turn_type)
            for t in session.turns
        ],
        candidate_profile=session.profile_snapshot,
        pushback_state=(state_row.pushback_state if state_row else {}),
        scenario_state=(state_row.scenario_state if state_row else {}),
        follow_up_queue=(state_row.follow_up_queue if state_row else []),
        follow_up_used=(state_row.follow_up_used if state_row else False),
    )


async def create_session(
    db: Session,
    provider: LLMProvider,
    *,
    user_id: str,
    role: str,
    mode: str = Mode.STANDARD,
    profile_id: str | None = None,
    target_turns: int = 6,
) -> InterviewSession:
    if not MIN_TURNS <= target_turns <= MAX_TURNS:
        raise ValueError(f"target_turns must be between {MIN_TURNS} and {MAX_TURNS} (PRD s5)")

    settings = get_settings()

    profile_snapshot = None
    if profile_id:
        from app.models.profile import CandidateProfile

        profile = db.query(CandidateProfile).filter_by(id=profile_id, user_id=user_id).first()
        if not profile:
            from app.errors import NotFound

            raise NotFound("Profile not found")
        if not profile.is_approved:
            from app.errors import ProfileNotApproved

            raise ProfileNotApproved("Profile must be approved before starting session")
        profile_snapshot = profile.structured_profile
    session = InterviewSession(
        user_id=user_id,
        role=role,
        mode=mode,
        status=SessionStatus.IN_PROGRESS,
        target_turns=target_turns,
        model_profile=settings.model_profile,
        profile_snapshot=profile_snapshot,
        model_name=settings.resolved_model_name,
        started_at=utcnow(),
    )
    db.add(session)
    db.flush()
    active_session_id.set(session.id)
    from app.ai.coverage_decision import initialize_plan_for_session

    initial_plan = initialize_plan_for_session(role=role, mode=mode, target_turns=target_turns)

    if mode == Mode.METRICS:
        from app.services.scenario_service import get_next_scenario

        scenario = get_next_scenario(db, role=role)
        if not scenario:
            raise ValueError(f"No scenarios available for role {role}")

        from app.services.dedup_service import record_asked_question

        initial_plan = await record_asked_question(
            plan=initial_plan,
            question_text=scenario.brief,
            turn_index=0,
            provider=provider,
        )

        state_row = SessionState(session_id=session.id)
        state_row.interview_plan = initial_plan.model_dump()
        state_row.scenario_state = {
            "scenario_id": scenario.id,
            "revealed_clues": [],
            "questions_asked": 0,
            "red_herrings_hit": 0,
        }
        db.add(state_row)

        db.add(
            SessionTurn(
                session_id=session.id,
                user_id=user_id,
                index=0,
                turn_type=TurnType.MAIN,
                scenario_id=scenario.id,
                question_text=scenario.brief,
            )
        )
    else:
        question = select_next_question(
            db, session_id=session.id, user_id=user_id, role=role, mode=mode
        )
        if mode == Mode.BEHAVIORAL and profile_snapshot:
            from app.ai.question_variant import generate_variation

            question = await generate_variation(db, provider, question, profile_snapshot)

        from app.services.dedup_service import record_asked_question

        initial_plan = await record_asked_question(
            plan=initial_plan,
            question_text=question.text,
            turn_index=0,
            provider=provider,
        )

        state_row = SessionState(session_id=session.id)
        state_row.interview_plan = initial_plan.model_dump()
        db.add(state_row)

        db.add(
            SessionTurn(
                session_id=session.id,
                user_id=user_id,
                index=0,
                turn_type=TurnType.MAIN,
                question_id=question.id,
                question_text=question.text,
            )
        )
    db.commit()
    db.refresh(session)
    return session


async def submit_answer(
    db: Session,
    provider: LLMProvider,
    *,
    session_id: str,
    user_id: str,
    answer_text: str,
) -> TurnResult:
    session = _get_session(db, session_id, user_id)
    active_session_id.set(session_id)
    finished_states = (
        SessionStatus.COMPLETED,
        SessionStatus.EVALUATING,
        SessionStatus.EVALUATED,
    )
    if session.status in finished_states:
        raise SessionAlreadyComplete(f"Session {session_id!r} is already finished")

    open_turn = next((t for t in session.turns if t.answer_text is None), None)
    if open_turn is None:
        raise SessionAlreadyComplete("There is no open question to answer")

    open_turn.answer_text = answer_text
    open_turn.answered_at = utcnow()

    # Layer 2 of design.md s8.2: heuristic pre-scan. Flag, never block -- a false positive
    # on a genuine answer must not brick the candidate's session
    # (.agents/rules/ai-prompt-rules.md s2).
    scan = scan_for_injection(answer_text)
    if scan.detected:
        db.add(
            GuardrailFlag(
                session_id=session.id,
                user_id=user_id,
                turn_id=open_turn.id,
                type="injection_attempt",
                severity="info",
                detail=scan.as_flag_detail(),
                shown_to_user=False,
            )
        )

    db.flush()

    answered = sum(1 for t in session.turns if t.answer_text is not None)
    if answered >= session.target_turns or open_turn.turn_type == TurnType.CLUE_REVEAL:
        try:
            from app.services.interview_plan_service import process_turn_and_update_plan

            await process_turn_and_update_plan(
                session=session,
                turn_index=open_turn.index,
                question_text=open_turn.question_text,
                answer_text=open_turn.answer_text or "",
                provider=provider,
                db=db,
            )
        except Exception as plan_err:
            logger.warning("Failed to update interview plan on final turn: %s", plan_err)

        complete_session(db, session_id=session_id, user_id=user_id)
        db.refresh(session)
        return TurnResult(session=session, turn=None, finished=True)

    # Cost ceiling check (design-v2.md s7.2)
    settings = get_settings()
    if session.total_cost_usd >= settings.session_cost_cap_usd:
        db.add(
            GuardrailFlag(
                session_id=session.id,
                user_id=user_id,
                turn_id=open_turn.id,
                type="cost_cap_reached",
                severity="warn",
                detail={
                    "total_cost_usd": session.total_cost_usd,
                    "cost_cap_usd": settings.session_cost_cap_usd,
                    "message": "Session reached the maximum cost ceiling and was concluded gracefully.",
                },
                shown_to_user=True,
            )
        )
        complete_session(db, session_id=session_id, user_id=user_id)
        db.commit()
        db.refresh(session)
        return TurnResult(session=session, turn=None, finished=True)

    state = build_state(db, session)
    next_turn = await _decide_next_turn(db, provider, session, state, open_turn)

    turn = SessionTurn(
        session_id=session.id,
        user_id=user_id,
        index=len(session.turns),
        turn_type=next_turn.turn_type,
        question_id=next_turn.question_id,
        question_text=next_turn.question_text,
    )
    db.add(turn)

    state_row = db.get(SessionState, session.id)
    if state_row is not None:
        state_row.follow_up_used = next_turn.turn_type == TurnType.FOLLOW_UP
        state_row.pushback_state = state.pushback_state
        if state_row.interview_plan:
            try:
                from app.schemas.interview_plan import InterviewPlanState
                from app.services.dedup_service import record_asked_question

                p = InterviewPlanState.model_validate(state_row.interview_plan)
                p = await record_asked_question(
                    plan=p,
                    question_text=next_turn.question_text,
                    turn_index=len(session.turns) - 1,
                    provider=provider,
                )
                state_row.interview_plan = p.model_dump()
            except Exception as rec_err:
                logger.warning("Failed to record asked fingerprint in submit_answer: %s", rec_err)

    if state.guardrail_flags:
        for flag in state.guardrail_flags:
            db.add(
                GuardrailFlag(
                    session_id=session.id,
                    user_id=user_id,
                    turn_id=open_turn.id,
                    type=flag["type"],
                    severity=flag["severity"],
                    detail=flag["detail"],
                    shown_to_user=flag["shown_to_user"],
                )
            )
        state.guardrail_flags.clear()

    db.commit()

    db.refresh(session)
    return TurnResult(session=session, turn=turn, finished=False)


async def _decide_next_turn(
    db: Session,
    provider: LLMProvider,
    session: InterviewSession,
    state: InterviewState,
    answered_turn: SessionTurn,
) -> NextTurn:
    from app.services.interview_plan_service import process_turn_and_update_plan

    # Update candidate mental model / interview plan coverage
    plan = await process_turn_and_update_plan(
        session=session,
        turn_index=answered_turn.index,
        question_text=answered_turn.question_text,
        answer_text=answered_turn.answer_text or "",
        provider=provider,
        db=db,
    )

    already_followed_up = answered_turn.turn_type == TurnType.FOLLOW_UP
    if session.mode == Mode.PRODUCT_SENSE and answered_turn.turn_type in (
        TurnType.MAIN,
        TurnType.PUSHBACK,
    ):
        from app.ai.interviewer import ask_next_product_sense

        pushback_text, close_summary, next_state_dict = await ask_next_product_sense(
            provider,
            state,
            answered_turn.question_text,
            answered_turn.answer_text or "",
        )

        state.pushback_state = next_state_dict

        if pushback_text:
            return NextTurn(
                question_text=pushback_text, turn_type=TurnType.PUSHBACK, question_id=None
            )
        elif close_summary:
            question = select_next_question(
                db,
                session_id=session.id,
                user_id=answered_turn.user_id,
                role=session.role,
                mode=session.mode,
            )
            return NextTurn(
                question_text=f"{close_summary}\n\n{question.text}",
                turn_type=TurnType.MAIN,
                question_id=question.id,
            )

    if session.mode == Mode.METRICS:
        from app.ai.scenario_engine import ScenarioEngine
        from app.services.scenario_service import get_scenario

        scenario_id = str(state.scenario_state.get("scenario_id") or "")
        scenario = get_scenario(db, scenario_id, session.role)
        if scenario is None:
            raise ValueError(f"Scenario {scenario_id!r} not found for role {session.role!r}")

        revealed_clues = state.scenario_state.get("revealed_clues", [])

        engine = ScenarioEngine(provider)
        matched_clue_id, response_text = await engine.process_turn(
            scenario,
            revealed_clues,
            answered_turn.answer_text or "",
            plan=plan,
            session_id=session.id,
        )

        if matched_clue_id and matched_clue_id not in revealed_clues:
            revealed_clues.append(matched_clue_id)
            state.scenario_state["revealed_clues"] = revealed_clues
            for clue in scenario.clues:
                if clue["id"] == matched_clue_id and clue.get("is_red_herring"):
                    state.scenario_state["red_herrings_hit"] = (
                        state.scenario_state.get("red_herrings_hit", 0) + 1
                    )

        state.scenario_state["questions_asked"] = state.scenario_state.get("questions_asked", 0) + 1

        # Check closing criteria
        must_name = scenario.closing_criteria.get("must_name", [])
        min_critical = scenario.closing_criteria.get("min_critical_clues", 2)

        critical_revealed = sum(
            1 for c in scenario.clues if c["id"] in revealed_clues and c.get("weight") == "critical"
        )

        candidate_answer_lower = (answered_turn.answer_text or "").lower()
        has_named = any(kw.lower() in candidate_answer_lower for kw in must_name)

        answered_count = sum(1 for t in session.turns if t.answer_text is not None)
        budget_exhausted = (
            answered_count >= session.target_turns - 1
        )  # -1 because clue_reveal is the last turn

        if (critical_revealed >= min_critical and has_named) or budget_exhausted:
            # Emit clue reveal
            ideal_str = ", ".join(scenario.ideal_path)
            reveal_text = f"{scenario.hidden_root_cause}\n\nIdeal investigation path: {ideal_str}"
            return NextTurn(
                question_text=reveal_text, turn_type=TurnType.CLUE_REVEAL, question_id=None
            )

        return NextTurn(question_text=response_text, turn_type=TurnType.MAIN, question_id=None)

    if not already_followed_up:
        needs_follow_up = False
        if session.mode == Mode.BEHAVIORAL or is_thin(answered_turn.answer_text):
            needs_follow_up = True

        if needs_follow_up:
            text = await generate_follow_up(
                provider,
                state,
                question=answered_turn.question_text,
                answer=answered_turn.answer_text or "",
            )
            if text:
                return NextTurn(question_text=text, turn_type=TurnType.FOLLOW_UP, question_id=None)

    settings = get_settings()
    if session.mode == Mode.STANDARD and settings.profile.supports_dynamic_interviewer:
        from app.ai.dynamic_interviewer import generate_next_turn_with_critic
        from app.services.retrieval_service import RetrievalService

        retrieved_chunks = await RetrievalService.query(
            db=db,
            provider=provider,
            query_text=answered_turn.answer_text or "",
            role=session.role,
            k=3,
        )

        dyn_out = await generate_next_turn_with_critic(
            provider=provider,
            plan=plan,
            role=session.role,
            mode=session.mode,
            candidate_profile=state.candidate_profile,
            turns=session.turns,
            retrieved_chunks=retrieved_chunks,
            last_candidate_answer=answered_turn.answer_text or "",
            session_id=session.id,
        )

        return NextTurn(
            question_text=dyn_out.question_text,
            turn_type=TurnType.MAIN,
            question_id=None,
        )

    question = select_next_question(
        db,
        session_id=session.id,
        user_id=answered_turn.user_id,
        role=session.role,
        mode=session.mode,
    )
    if session.mode == Mode.BEHAVIORAL and state.candidate_profile:
        from app.ai.question_variant import generate_variation

        question = await generate_variation(db, provider, question, state.candidate_profile)

    return NextTurn(question_text=question.text, turn_type=TurnType.MAIN, question_id=question.id)


def complete_session(db: Session, *, session_id: str, user_id: str) -> InterviewSession:
    session = _get_session(db, session_id, user_id)
    session.status = SessionStatus.COMPLETED
    session.ended_at = utcnow()
    db.commit()
    db.refresh(session)
    # Phase 3 enqueues the evaluation job here.
    return session


def get_session(db: Session, *, session_id: str, user_id: str) -> InterviewSession:
    return _get_session(db, session_id, user_id)


def delete_session(db: Session, *, session_id: str, user_id: str) -> None:
    """Permanently delete a caller-owned session and everything hanging off it.

    Interview-engine children cascade via the ORM ``delete-orphan`` relationships;
    the rest (eval jobs/results, guardrail flags, competency snapshots, feedback)
    cascade via ``ON DELETE CASCADE`` (SQLite honours it under PRAGMA foreign_keys).
    """
    session = _get_session(db, session_id, user_id)
    db.delete(session)
    db.commit()


def list_sessions(db: Session, *, user_id: str) -> list[InterviewSession]:
    return list(
        db.scalars(
            select(InterviewSession)
            .where(InterviewSession.user_id == user_id)
            .order_by(InterviewSession.created_at.desc())
        ).all()
    )
