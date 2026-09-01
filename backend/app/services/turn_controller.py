"""V2 TurnController — single orchestration boundary for one turn.

Phase 3.0.1: orchestration boundary. Phase 3.0.2: regeneration loop.
Phase 3.0.3: delegates termination. Phase 3.0.4: SSE event emission.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession

from app.ai.difficulty_engine import DifficultyEngine
from app.ai.provider import LLMProvider
from app.config import get_settings
from app.errors import (
    NotFound,
    SessionAlreadyComplete,
    TurnAlreadySubmitted,
)
from app.models.enums import SessionStatus
from app.models.session import InterviewSession, SessionTurn
from app.schemas.difficulty import DifficultyVector
from app.schemas.internal_events import (
    FallbackEvent,
    GenerationCompleteEvent,
    GenerationFailedEvent,
    GenerationStartedEvent,
    GenerationValidatingEvent,
    InternalEvent,
    TerminationFinalEvent,
    TurnCompletedEvent,
    TurnProcessingEvent,
    TurnStartedEvent,
)
from app.schemas.interview_budget import InterviewBudget
from app.schemas.planner_decision import PlannerDecision
from app.schemas.termination import TerminationDecision
from app.schemas.turn_analysis import TurnAnalysis
from app.schemas.turn_controller import V2TurnOutput

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# Difficulty label to numeric level mapping
_LABEL_TO_LEVEL: dict[str, int] = {
    "beginner": 1,
    "standard": 2,
    "hard": 3,
    "expert": 4,
}


def _label_to_level(label: str) -> int:
    """Map a difficulty label string to a numeric level."""
    return _LABEL_TO_LEVEL.get(label.lower().strip(), 2)


class TurnController:
    """Orchestrates the V2 turn lifecycle.

    Receives DB + provider via constructor. Delegates to:
    turn_analyzer_service, planner_service, dynamic_interviewer,
    critic. Returns candidate-safe V2TurnOutput.
    """

    def __init__(self, db: DBSession, provider: LLMProvider) -> None:
        self._db = db
        self._provider = provider
        self._emit: Callable[[InternalEvent], None] | None = None

    def _emit_event(self, event: InternalEvent) -> None:
        """Emit an internal event if a callback is registered.

        When no callback is set (REST endpoint), this is a no-op.
        When set (SSE endpoint), the callback translates to public SSE events.
        Phase 3.0.4: SSE transport layer.
        """
        if self._emit is not None:
            self._emit(event)

    # Prevent architecture test false positive on the module docstring.
    # All prompts live as versioned files under app/ai/prompts/ per
    # .agents/rules/ai-prompt-rules.md. The docstring above is a
    # module doc, not a prompt.

    async def orchestrate_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        answer_text: str,
        client_turn_id: str | None = None,
        modality: str = "text",
        event_callback: Callable[[InternalEvent], None] | None = None,
    ) -> V2TurnOutput:
        """Execute the full V2 turn lifecycle.

        Steps: validate → create turn → analyze → plan → terminate →
        generate → persist → return candidate-safe response.

        When event_callback is provided (SSE transport), candidate-safe
        InternalEvents are emitted at lifecycle points.
        """
        self._emit = event_callback  # store for internal helpers
        started_at = time.perf_counter()

        # --- Step 1: Load and validate session ---
        session = self._load_session(session_id, user_id)

        # --- Step 2: Check session not already complete ---
        finished_states = (
            SessionStatus.COMPLETED,
            SessionStatus.EVALUATING,
            SessionStatus.EVALUATED,
        )
        if session.status in finished_states:
            raise SessionAlreadyComplete(f"Session {session_id!r} is already finished")

        # Reject paused sessions - they must be resumed first
        if session.status == SessionStatus.PAUSED:
            raise SessionAlreadyComplete(
                f"Session {session_id!r} is paused. Resume the session before submitting turns."
            )
        # A genuinely abandoned session is dead and cannot accept turns
        # (runtime-audit BUG-H1/H3: PAUSED and ABANDONED are distinct).
        if session.status == SessionStatus.ABANDONED:
            raise SessionAlreadyComplete(
                f"Session {session_id!r} was abandoned and cannot accept new turns."
            )

        # --- Bootstrap: opening question for a fresh session ---
        # When the frontend lands on InterviewPage it submits an empty answer
        # to fetch the first question. We detect this early and skip all the
        # answer-processing pipeline (analyzer, planner, termination) since
        # there is no candidate answer to evaluate yet.
        is_bootstrap = (not session.turns and not answer_text.strip()) or (
            len(session.turns) == 1
            and session.turns[0].index == 0
            and session.turns[0].answer_text is None
            and not answer_text.strip()
        )
        if is_bootstrap:
            return await self._bootstrap_opening_question(
                session=session,
                session_id=session_id,
                user_id=user_id,
                client_turn_id=client_turn_id,
                modality=modality,
            )

        # --- Step 3: Check for duplicate client_turn_id ---
        if client_turn_id:
            existing = (
                self._db.query(SessionTurn)
                .filter_by(session_id=session_id, client_turn_id=client_turn_id)
                .first()
            )
            if existing and existing.answer_text is not None:
                raise TurnAlreadySubmitted(
                    f"Turn with client_turn_id {client_turn_id!r} already submitted"
                )

        # --- Step 4: Reuse open pending turn or create turn record ---
        now = datetime.now(UTC).replace(tzinfo=None)

        pending_turn = (
            self._db.query(SessionTurn)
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
                self._db.query(SessionTurn.index)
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
            self._db.add(turn)
            turn_index = next_index

        self._db.commit()  # Commit to persist turn and release write lock before LLM calls

        self._emit_event(TurnStartedEvent(
            session_id=session_id, turn_index=turn_index,
        ))

        answered_count = sum(
            1
            for t in self._db.query(SessionTurn)
            .filter_by(session_id=session_id, user_id=user_id)
            .all()
            if t.answer_text
        )
        if answered_count == 0:
            answered_count = 1

        # --- Step 5: TurnAnalyzer (if enabled) ---
        # Skip for very short answers — analyzer adds an API call but provides
        # minimal signal when the candidate has spoken fewer than 15 words.
        analysis_result = None
        settings = get_settings()
        word_count = len(answer_text.split()) if answer_text.strip() else 0
        if settings.v2_turn_analyzer_enabled and word_count >= 15:
            self._emit_event(TurnProcessingEvent(
                session_id=session_id, turn_index=turn_index,
                status="analyzing", message="Analyzing your response...",
                progress=0.1,
            ))
            analysis_result = await self._call_analyzer(session, turn)
            if analysis_result is not None:
                plan = self._get_plan(session)
                if plan is not None:
                    from app.ai.coverage_decision import apply_coverage_decision
                    from app.schemas.interview_plan import (
                        CoverageClassificationItem,
                        CoverageClassificationResult,
                    )

                    cls_items = [
                        CoverageClassificationItem(
                            dimension_id=c.dimension_id,
                            assessed_quality=c.assessed_quality,
                            evidence_snippet=c.evidence_snippet,
                            confidence=c.confidence,
                            reasoning=c.reasoning,
                        )
                        for c in analysis_result.coverage_classifications
                    ]
                    cls_res = CoverageClassificationResult(
                        targeted_dimensions=cls_items,
                        turn_quality=analysis_result.overall_turn_quality or "adequate",
                    )
                    updated_plan = apply_coverage_decision(
                        current_plan=plan,
                        classification=cls_res,
                        turn_index=turn_index,
                    )
                    self._persist_plan(session, updated_plan)

        # --- Step 5b: Difficulty Engine (if enabled) ---
        if settings.v2_difficulty_enabled and analysis_result is not None:
            self._call_difficulty_engine(
                session=session,
                analysis_result=analysis_result,
            )

        # --- Step 5c: Runtime budget update (4.3.2) ---
        # Deterministically update elapsed_minutes, elapsed_turns, and
        # remaining fields after this turn. Persisted budget_state feeds
        # both Planner and TerminationEngine in subsequent steps.
        answered_count_after = sum(1 for t in self._db.query(
            SessionTurn
        ).filter_by(session_id=session_id, user_id=user_id).all()
            if t.answer_text)
        if answered_count_after == 0:
            answered_count_after = 1  # current turn has answer_text
        updated_budget = self._update_runtime_budget(
            session=session,
            answered_count=answered_count_after,
        )

        # --- Step 6: Candidate end detection (deterministic, before planner) ---
        user_requested_end = False
        if settings.v2_termination_enabled:
            from app.ai.termination_engine import detect_candidate_end
            user_requested_end = detect_candidate_end(answer_text)
            if user_requested_end:
                logger.info(
                    "Candidate end detected for session %s at turn %d",
                    session_id, turn_index,
                )

        # --- Step 7: InterviewPlanner (if enabled, skip if candidate ended) ---
        planner_decision_result = None
        if (
            settings.v2_planner_enabled
            and analysis_result is not None
            and not user_requested_end
        ):
            self._emit_event(TurnProcessingEvent(
                session_id=session_id, turn_index=turn_index,
                status="planning", message="Planning next question...",
                progress=0.3,
            ))
            planner_decision_result = await self._call_planner(
                session, turn, analysis_result
            )

        # --- Step 8: Termination evaluation ---
        termination_decision = None
        max_turns = session.safety_max_turns or 12
        if settings.v2_termination_enabled:
            termination_decision = self._call_termination(
                session=session,
                answered_count=answered_count,
                analysis_result=analysis_result,
                user_requested_end=user_requested_end,
                updated_budget=updated_budget,
            )

        # Determine if interview should finish
        termination_warning = None
        if termination_decision is not None:
            is_finished = termination_decision.should_terminate
            termination_reason = (
                termination_decision.reason.value
                if termination_decision.reason and hasattr(termination_decision.reason, "value")
                else termination_decision.reason
            )
            # Advisory warning: not terminating but conditions are approaching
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
                termination_warning = self._warning_message(reason_val)
        else:
            # Fallback: legacy turn-count check when termination engine is disabled
            is_finished = answered_count >= max_turns
            termination_reason = "safety_turn_budget" if is_finished else None

        if is_finished:
            session.status = SessionStatus.COMPLETED
            session.ended_at = datetime.now(UTC).replace(tzinfo=None)
            session.termination_reason = termination_reason
            self._emit_event(TerminationFinalEvent(
                session_id=session_id, turn_index=turn_index,
                reason=termination_reason or "session_complete",
                final_turn_index=turn_index,
                total_turns=answered_count,
                termination_summary="Interview complete",
            ))

        # --- Step 9: DynamicInterviewer + Critic ---
        next_question_text = None
        next_question_turn_type = "main"
        if not is_finished:
            self._emit_event(TurnProcessingEvent(
                session_id=session_id, turn_index=turn_index,
                status="generating", message="Generating next question...",
                progress=0.5,
            ))
            result = await self._call_generation(
                session=session,
                turn=turn,
                answer_text=answer_text,
                planner_decision=planner_decision_result,
            )
            if result and isinstance(result, (tuple, list)) and len(result) >= 2:
                next_question_text, next_question_turn_type = result[0], result[1]
            elif isinstance(result, str):
                next_question_text = result

        # --- Step 9b: Persist pending next question if interview continues ---
        if not is_finished and next_question_text:
            next_turn_idx = turn_index + 1
            existing_next = (
                self._db.query(SessionTurn)
                .filter_by(session_id=session_id, index=next_turn_idx)
                .first()
            )
            if existing_next is None:
                next_turn = SessionTurn(
                    session_id=session_id,
                    user_id=user_id,
                    index=next_turn_idx,
                    turn_type=next_question_turn_type or "main",
                    question_text=next_question_text,
                    answer_text=None,
                    modality=modality or session.modality or "text",
                    asked_at=datetime.now(UTC).replace(tzinfo=None),
                    answered_at=None,
                )
                self._db.add(next_turn)
            else:
                existing_next.question_text = next_question_text
                existing_next.turn_type = next_question_turn_type or "main"

        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        turn.total_latency_ms = elapsed_ms
        turn.turn_status = "completed"
        if planner_decision_result is not None:
            td = getattr(planner_decision_result, "target_dimension", None)
            if isinstance(td, str):
                turn.target_dimension = td
            obj = getattr(planner_decision_result, "objective", None)
            if isinstance(obj, str):
                turn.objective = obj
            if isinstance(next_question_turn_type, str):
                turn.move_type = next_question_turn_type

        # Sync session.total_cost_usd with accumulated cost from this turn
        from app.ai.provider import get_session_accumulated_cost
        acc_cost = get_session_accumulated_cost(session_id)
        if acc_cost > (session.total_cost_usd or 0.0):
            session.total_cost_usd = acc_cost

        # --- Step 10: Persist ---
        try:
            self._db.commit()
        except IntegrityError:
            self._db.rollback()
            logger.warning("IntegrityError committing turn for session %s", session_id)
        self._db.refresh(session)

        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        logger.info(
            "TurnController turn_index=%d elapsed_ms=%d is_finished=%s reason=%s",
            turn_index,
            elapsed_ms,
            is_finished,
            termination_reason,
        )

        # Recount after refresh — the new turn is now in session.turns
        final_answered = sum(1 for t in session.turns if t.answer_text)

        # --- Emit completion event ---
        self._emit_event(TurnCompletedEvent(
            session_id=session_id, turn_index=turn_index,
            question_text=next_question_text or "",
            answer_text=answer_text,
            turn_type=next_question_turn_type,
        ))

        # --- Step 11: Assemble candidate-safe response ---
        return self._build_output(
            session=session,
            turn_index=turn_index,
            client_turn_id=client_turn_id,
            next_question=next_question_text,
            next_turn_type=next_question_turn_type,
            is_finished=is_finished,
            answered_count=final_answered,
            max_turns=max_turns,
            termination_reason=termination_reason,
            termination_warning=termination_warning,
        )

    # ------------------------------------------------------------------
    # Internal: load and validate
    # ------------------------------------------------------------------

    def _load_session(self, session_id: str, user_id: str) -> InterviewSession:
        """Load a session and verify user ownership."""
        session = (
            self._db.query(InterviewSession)
            .filter_by(id=session_id, user_id=user_id)
            .first()
        )
        if session is None:
            raise NotFound(f"No session {session_id!r}")
        return session

    async def _bootstrap_opening_question(
        self,
        *,
        session: InterviewSession,
        session_id: str,
        user_id: str,
        client_turn_id: str | None,
        modality: str = "text",
    ) -> V2TurnOutput:
        """Generate the opening question for a freshly created session.

        Called when the frontend lands on InterviewPage and submits an empty
        bootstrap turn. No candidate answer exists yet — we skip all evaluation
        pipeline steps and go straight to question generation.
        """
        from datetime import UTC, datetime

        from app.models.enums import SessionStatus
        from app.models.session import SessionTurn

        now = datetime.now(UTC).replace(tzinfo=None)

        # --- Idempotency guard ---
        # If a concurrent or duplicate request already created turn 0, return it
        # immediately without generating a second opening question.
        existing_turn_0 = (
            self._db.query(SessionTurn)
            .filter_by(session_id=session_id, index=0)
            .first()
        )
        if existing_turn_0 is not None and existing_turn_0.question_text:
            max_turns = session.safety_max_turns or 12
            return self._build_output(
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

        # Transition session to IN_PROGRESS and flush immediately so any concurrent
        # bootstrap requests see the transition and won't race into generation.
        if session.status == SessionStatus.CREATED:
            session.status = SessionStatus.IN_PROGRESS
            session.started_at = now
            self._db.flush()

        # Build a minimal planner decision so _call_generation has context
        from app.schemas.planner_decision import PlannerDecision
        planner_decision = PlannerDecision(
            target_dimension="opening",
            objective="Ask an engaging opening interview question for this role and mode",
            rationale="Opening question bootstrap",
        )

        # Generate the first question
        opening_question: str | None = None
        next_turn_type = "main"
        try:
            result = await self._call_generation(
                session=session,
                turn=None,  # No turn yet — _call_generation handles None safely
                answer_text="",
                planner_decision=planner_decision,
                fast_path=True,  # single LLM call; no retrieval/dedup/critic
            )
            if result is not None:
                opening_question, next_turn_type = result
        except Exception:
            logger.exception("Failed to generate opening question for session %s", session_id)

        if not opening_question:
            # Fallback to seed bank
            from app.services.fallback_bank import get_fallback_question
            opening_question = get_fallback_question(mode=session.mode, role=session.role)

        # Persist a turn record with the opening question (no answer yet)
        turn = SessionTurn(
            session_id=session_id,
            user_id=user_id,
            index=0,
            turn_type=next_turn_type,
            question_text=opening_question,
            answer_text=None,
            client_turn_id=client_turn_id,
            modality=modality or session.modality or "text",
            asked_at=now,
            answered_at=None,
        )
        self._db.add(turn)
        try:
            self._db.commit()
        except IntegrityError:
            self._db.rollback()
            existing_turn_0 = (
                self._db.query(SessionTurn)
                .filter_by(session_id=session_id, index=0)
                .first()
            )
            if existing_turn_0 is not None and existing_turn_0.question_text:
                opening_question = existing_turn_0.question_text
                next_turn_type = existing_turn_0.turn_type or "main"
            self._db.refresh(session)
        else:
            self._db.refresh(session)

        max_turns = session.safety_max_turns or 12

        return self._build_output(
            session=session,
            turn_index=0,
            client_turn_id=client_turn_id,
            next_question=opening_question,
            next_turn_type=next_turn_type,
            is_finished=False,
            answered_count=0,
            max_turns=max_turns,
            status_message="Interview started",
        )

    # ------------------------------------------------------------------
    # Internal: termination evaluation (Phase 3.0.3)
    # ------------------------------------------------------------------

    def _call_termination(
        self,
        *,
        session: InterviewSession,
        answered_count: int,
        analysis_result: TurnAnalysis | None,
        user_requested_end: bool,
        updated_budget: InterviewBudget | None = None,
    ) -> TerminationDecision:
        """Delegate to TerminationEngine for termination evaluation."""
        from app.ai.termination_engine import check_termination

        # Reconstruct InterviewPlanState for evidence sufficiency check
        plan = None
        if session.state and session.state.interview_plan:
            try:
                from app.schemas.interview_plan import InterviewPlanState
                plan = InterviewPlanState.model_validate(session.state.interview_plan)
            except Exception:
                pass

        analysis_quality = None
        if analysis_result is not None:
            analysis_quality = analysis_result.overall_turn_quality

        # Check cost cap from session cost config
        settings = get_settings()
        cost_cap_reached = (
            session.total_cost_usd >= settings.v2_session_cost_cap_usd
            if settings.v2_session_cost_cap_usd > 0
            else False
        )

        # answered_count + 1: include the current turn being processed
        # (the turn record was already created in Step 4)
        return check_termination(
            session_id=session.id,
            depth=session.depth or "medium",
            elapsed_turns=answered_count + 1,
            started_at=session.started_at,
            paused_seconds=session.paused_seconds or 0,
            safety_max_turns=session.safety_max_turns,
            plan=plan,
            analysis_quality=analysis_quality,
            user_requested_end=user_requested_end,
            cost_cap_reached=cost_cap_reached,
            budget=updated_budget,
        )

    @staticmethod
    def _warning_message(reason: str) -> str:
        """Convert a termination reason to a candidate-safe warning message.

        Never exposes internal authority, budget mechanics, or reasoning.
        """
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

    # ------------------------------------------------------------------
    # Internal: difficulty engine (Phase 4.1)
    # ------------------------------------------------------------------

    def _call_difficulty_engine(
        self,
        *,
        session: InterviewSession,
        analysis_result: TurnAnalysis,
    ) -> None:
        """Run DifficultyEngine calibration and persist results.

        Updates:
        - InterviewPlanState.difficulty_level (in session state JSON)
        - InterviewSession.difficulty_label (string label)
        - InterviewSession.difficulty_vector (serialized vector)

        On failure: preserves previous difficulty, logs warning,
        interview continues.
        """
        try:
            # Load current vector from session or calibrate from starting level
            current_vector = None
            if session.difficulty_vector:
                try:
                    current_vector = DifficultyVector.model_validate(
                        session.difficulty_vector
                    )
                except Exception:
                    pass

            if current_vector is None:
                # Calibrate from the session's difficulty label
                start_level = _label_to_level(
                    session.difficulty_label or "standard"
                )
                current_vector = DifficultyEngine.calibrate_starting_difficulty(
                    start_level, mode=session.mode
                )

            # Get oscillation counters from plan
            consecutive_strong = 0
            consecutive_weak = 0
            turns_since_change = 5  # safe default: allow change
            plan = self._get_plan(session)
            if plan is not None:
                consecutive_strong = plan.consecutive_strong_turns
                consecutive_weak = plan.consecutive_weak_turns
                # Estimate turns since last change from total_turns_covered
                turns_since_change = max(
                    1, plan.total_turns_covered - plan.consecutive_strong_turns
                    - plan.consecutive_weak_turns
                )

            # Adapt difficulty
            new_vector = DifficultyEngine.adapt_difficulty(
                current_vector=current_vector,
                analysis=analysis_result,
                mode=session.mode,
                consecutive_strong=consecutive_strong,
                consecutive_weak=consecutive_weak,
                turns_since_level_change=turns_since_change,
            )

            # Persist to session
            session.difficulty_label = new_vector.level_label.lower()
            session.difficulty_vector = new_vector.model_dump(mode="json")

            # Update plan difficulty_level if plan exists
            if plan is not None:
                plan.difficulty_level = new_vector.overall_level
                self._persist_plan(session, plan)

            logger.info(
                "DifficultyEngine session=%s level=%d (%s)",
                session.id,
                new_vector.overall_level,
                new_vector.level_label,
            )

        except Exception as err:
            logger.warning(
                "DifficultyEngine failed for session %s: %s",
                session.id,
                err,
            )
            # Safe fallback: preserve previous difficulty
            # No exception propagation — interview continues

    def _get_plan(self, session: InterviewSession):  # type: ignore[no-untyped-def]
        """Load InterviewPlanState from session state, or None."""
        if session.state and session.state.interview_plan:
            try:
                from app.schemas.interview_plan import InterviewPlanState
                return InterviewPlanState.model_validate(
                    session.state.interview_plan
                )
            except Exception:
                pass
        return None

    def _persist_plan(self, session: InterviewSession, plan) -> None:  # type: ignore[no-untyped-def]
        """Persist updated plan back to session state, merging into existing state."""
        from app.models.session import SessionState

        state_row = self._db.get(SessionState, session.id)
        if state_row is not None:
            existing = dict(state_row.interview_plan or {})
            existing.update(plan.model_dump())
            state_row.interview_plan = existing
            self._db.flush()

    # ------------------------------------------------------------------
    # Internal: runtime budget update (Phase 4.3.2)
    # ------------------------------------------------------------------

    def _update_runtime_budget(
        self,
        *,
        session: InterviewSession,
        answered_count: int,
    ) -> InterviewBudget:
        """Deterministically update runtime budget after a completed turn.

        Persists the updated budget_state to session_state.interview_plan
        so that Planner and TerminationEngine receive current state.

        Phase 4.3.2 — Runtime Budget Updates.
        """
        from app.services.budget_service import update_budget_after_turn

        try:
            return update_budget_after_turn(
                db=self._db,
                session=session,
                answered_count=answered_count,
            )
        except Exception as err:
            logger.warning(
                "Runtime budget update failed for session %s: %s",
                session.id,
                err,
            )
            # Fallback: build budget from session fields so downstream
            # consumers still get a usable budget
            from app.schemas.interview_budget import create_budget
            budget = create_budget(
                session.depth if session.depth else "medium"  # type: ignore[arg-type]
            )
            budget.elapsed_turns = answered_count
            if session.started_at:
                from datetime import UTC, datetime
                now = datetime.now(UTC).replace(tzinfo=None)
                elapsed = now - session.started_at
                budget.elapsed_minutes = max(0.0, elapsed.total_seconds() / 60.0)
            if session.safety_max_turns is not None:
                budget.safety_max_turns = session.safety_max_turns
            return budget

    # ------------------------------------------------------------------
    # Internal: component calls (error handling at orchestration level)
    # ------------------------------------------------------------------

    async def _call_analyzer(
        self, session: InterviewSession, turn: SessionTurn
    ) -> TurnAnalysis | None:
        """Run TurnAnalyzer. Returns TurnAnalysis or None on failure."""
        try:
            from app.services.turn_analyzer_service import run_turn_analysis

            return await run_turn_analysis(
                db=self._db,
                provider=self._provider,
                session=session,
                answered_turn=turn,
                persist=True,
            )
        except Exception as err:
            logger.warning(
                "V2 TurnAnalyzer failed for turn %s: %s", turn.id, err
            )
            return None

    async def _call_planner(
        self, session: InterviewSession, turn: SessionTurn, analysis: TurnAnalysis
    ) -> PlannerDecision | None:
        """Run InterviewPlanner. Returns PlannerDecision or None on failure."""
        try:
            from app.services.planner_service import run_planner

            return await run_planner(
                db=self._db,
                provider=self._provider,
                session=session,
                answered_turn=turn,
                analysis=analysis,
                persist=True,
            )
        except Exception as err:
            logger.warning(
                "V2 InterviewPlanner failed for turn %s: %s", turn.id, err
            )
            return None

    async def _call_generation(
        self,
        *,
        session: InterviewSession,
        turn: SessionTurn,
        answer_text: str,
        planner_decision: PlannerDecision,
        fast_path: bool = False,
    ) -> tuple[str, str] | None:
        """V2 regeneration loop: generate -> dedup -> critic -> retry -> fallback.

        ``fast_path=True`` is used for the opening question: there are no prior
        questions to dedup against and retrieval on an empty answer is noise, so
        we do a single generation call and skip retrieval/dedup/critic/retries.
        This turns a ~4-10 LLM-call bootstrap into a single call.
        """
        from app.ai.critic import run_critic_pass
        from app.ai.dynamic_interviewer import (
            CRITIC_EVENT_LOG,
            REGENERATION_CONTEXT_TEMPLATE,
            _extract_asked_questions,
            generate_question,
        )
        from app.schemas.critic import CriticEvent, CriticResult
        from app.schemas.interview_plan import CoverageStatus
        from app.services.dedup_service import check_question_duplicate
        from app.services.fallback_bank import get_fallback_question
        from app.services.retrieval_service import RetrievalService

        MAX_RETRIES = 2  # 1 initial + 2 retries = 3 total attempts
        current_turn_index = len(session.turns) + 1

        # --- Build shared context ---
        try:
            # Reconstruct InterviewPlanState
            from app.ai.coverage_decision import initialize_plan_for_session
            from app.schemas.interview_plan import InterviewPlanState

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

            from app.schemas.interview_plan import QuestionFingerprint
            existing_fp_turns = {fp.turn_index for fp in current_plan.asked_fingerprints}
            for t in session.turns:
                if t.question_text and t.index not in existing_fp_turns:
                    current_plan.asked_fingerprints.append(
                        QuestionFingerprint(
                            turn_index=t.index,
                            question_text=t.question_text,
                        )
                    )

            # Retrieve corpus guidance (skipped on the fast path — there is no
            # candidate answer to retrieve against for the opening question).
            if fast_path or not answer_text.strip():
                retrieved_chunks = []
            else:
                retrieved_chunks = await RetrievalService.query(
                    db=self._db,
                    provider=self._provider,
                    query_text=answer_text,
                    role=session.role,
                    k=3,
                )

            # Get hidden root cause for Metrics mode (only for Critic leak detection)
            hidden_root_cause = None
            if session.mode == "metrics" and session.state and session.state.scenario_state:
                from app.services.scenario_service import get_scenario

                scenario_id = session.state.scenario_state.get("scenario_id")
                if scenario_id:
                    scenario = get_scenario(self._db, scenario_id, session.role)
                    if scenario:
                        hidden_root_cause = scenario.hidden_root_cause

            asked_questions = _extract_asked_questions(session.turns)
        except Exception as err:
            turn_id = turn.id if turn is not None else "bootstrap"
            logger.warning(
                "V2 generation context setup failed for turn %s: %s", turn_id, err
            )
            return None

        # --- Regeneration loop ---
        regeneration_context = ""
        gen_start_time = time.perf_counter()

        for attempt in range(1, MAX_RETRIES + 2):  # 1 initial + MAX_RETRIES
            self._emit_event(GenerationStartedEvent(
                session_id=session.id, turn_index=current_turn_index,
            ))
            try:
                gen_output = await generate_question(
                    provider=self._provider,
                    plan=current_plan,
                    role=session.role,
                    mode=session.mode,
                    candidate_profile=session.profile_snapshot,
                    turns=session.turns,
                    retrieved_chunks=retrieved_chunks,
                    last_candidate_answer=answer_text,
                    session_id=session.id,
                    planner_decision=planner_decision,
                    regeneration_context=regeneration_context,
                )
            except Exception as gen_err:
                logger.warning(
                    "V2 generation failed on attempt %d/%d for turn %s: %s",
                    attempt,
                    MAX_RETRIES + 1,
                    turn.id if turn is not None else "bootstrap",
                    gen_err,
                )
                break  # Generation failure → fallback

            proposed_q = gen_output.question_text.strip()

            # Fast path (opening question): accept the first generation as-is.
            if fast_path:
                if not proposed_q:
                    break  # empty generation → fallback bank
                return (gen_output.question_text, gen_output.move or "main")

            # Dedup check
            try:
                is_dup, _dup_score, matched_fp = await check_question_duplicate(
                    proposed_q, current_plan.asked_fingerprints, self._provider
                )
            except Exception as dedup_err:
                logger.warning("Dedup check failed on attempt %d: %s", attempt, dedup_err)
                is_dup, matched_fp = False, None

            self._emit_event(GenerationValidatingEvent(
                session_id=session.id, turn_index=current_turn_index,
                attempt=attempt,
                proposed_question=proposed_q,
            ))

            if is_dup and matched_fp:
                critic_res = CriticResult(
                    on_topic=True,
                    repeats_prior_question=True,
                    leaks_hidden_scenario_info=False,
                    appropriate_difficulty=True,
                    demeaning_or_unfair=False,
                    objection=f"Question is a duplicate of turn {matched_fp.turn_index}: "
                    f"'{matched_fp.question_text[:50]}...'",
                    verdict="regenerate",
                )
            else:
                # Critic validation
                try:
                    critic_res = await run_critic_pass(
                        provider=self._provider,
                        proposed_question=proposed_q,
                        plan=current_plan,
                        role=session.role,
                        mode=session.mode,
                        asked_questions=asked_questions,
                        hidden_root_cause=hidden_root_cause,
                        session_id=session.id,
                        planner_decision=planner_decision,
                    )
                except Exception as critic_err:
                    logger.warning(
                        "V2 Critic failed on attempt %d for turn %s: %s",
                        attempt,
                        turn.id if turn is not None else "bootstrap",
                        critic_err,
                    )
                    # Critic system failure → accept generation as safe
                    event = CriticEvent(
                        session_id=session.id,
                        turn_index=current_turn_index,
                        attempt=attempt,
                        verdict="pass",
                        objection=f"Critic system failure: {critic_err}",
                        proposed_question=proposed_q,
                        move=gen_output.move,
                        targets_dimension=gen_output.targets_dimension,
                    )
                    CRITIC_EVENT_LOG.append(event)
                    logger.info(
                        "Critic failure → accepting turn %d attempt %d: '%s'",
                        current_turn_index,
                        attempt,
                        proposed_q[:60],
                    )
                    return (gen_output.question_text, gen_output.move or "main")

            # Record critic event
            event = CriticEvent(
                session_id=session.id,
                turn_index=current_turn_index,
                attempt=attempt,
                verdict=critic_res.verdict,
                objection=critic_res.objection,
                proposed_question=proposed_q,
                move=gen_output.move,
                targets_dimension=gen_output.targets_dimension,
            )
            CRITIC_EVENT_LOG.append(event)

            if critic_res.verdict == "pass":
                logger.info(
                    "V2 Critic PASSED turn %d (attempt %d): '%s'",
                    current_turn_index,
                    attempt,
                    proposed_q[:60],
                )
                gen_end_time = time.perf_counter()
                generation_latency_ms = int((gen_end_time - gen_start_time) * 1000)
                self._emit_event(GenerationCompleteEvent(
                    session_id=session.id, turn_index=current_turn_index,
                    question_text=gen_output.question_text,
                    turn_type=gen_output.move or "main",
                    targets_dimension=gen_output.targets_dimension,
                    generation_latency_ms=generation_latency_ms,
                    critic_latency_ms=0,  # Would need critic timing instrumentation
                    was_regenerated=attempt > 1,
                    regeneration_attempts=attempt - 1,
                ))
                from app.services.dedup_service import record_asked_question
                try:
                    current_plan = await record_asked_question(
                        plan=current_plan,
                        question_text=gen_output.question_text,
                        turn_index=current_turn_index,
                        provider=self._provider,
                    )
                    self._persist_plan(session, current_plan)
                except Exception as rec_err:
                    logger.warning("Failed to record asked question fingerprint: %s", rec_err)

                return (gen_output.question_text, gen_output.move or "main")

            # Critic rejected → set up regeneration context for next attempt
            logger.warning(
                "V2 Critic REJECTED turn %d attempt %d/%d: %s",
                current_turn_index,
                attempt,
                MAX_RETRIES + 1,
                critic_res.objection,
            )
            regeneration_context = (
                REGENERATION_CONTEXT_TEMPLATE.format(
                    question_text=proposed_q,
                    objection=critic_res.objection,
                )
            )

        # --- Fallback: all attempts exhausted or generation failed ---
        self._emit_event(GenerationFailedEvent(
            session_id=session.id, turn_index=current_turn_index,
        ))
        target_dim = (
            weak[0]
            if (
                weak := [
                    d
                    for d, c in current_plan.coverage.items()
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

        fallback_event = CriticEvent(
            session_id=session.id,
            turn_index=current_turn_index,
            attempt=MAX_RETRIES + 1,
            verdict="fallback",
            objection="Max regenerate retries exceeded without critic pass.",
            proposed_question=fallback_q,
            move="fallback",
            targets_dimension=target_dim or "general",
        )
        CRITIC_EVENT_LOG.append(fallback_event)
        logger.warning(
            "V2 generation fallback activated for turn %d: '%s'",
            current_turn_index,
            fallback_q[:60],
        )
        self._emit_event(FallbackEvent(
            session_id=session.id, turn_index=current_turn_index,
            question_text=fallback_q,
            fallback_reason="Max regenerate retries exceeded",
            target_dimension=target_dim,
        ))
        from app.services.dedup_service import record_asked_question
        try:
            current_plan = await record_asked_question(
                plan=current_plan,
                question_text=fallback_q,
                turn_index=current_turn_index,
                provider=self._provider,
            )
            self._persist_plan(session, current_plan)
        except Exception as rec_err:
            logger.warning("Failed to record fallback fingerprint: %s", rec_err)

        return (fallback_q, "fallback")

    # ------------------------------------------------------------------
    # Internal: response assembly
    # ------------------------------------------------------------------

    def _build_output(
        self,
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
        """
        if status_message is None:
            status_message = "Turn submitted"
            if is_finished:
                status_message = "Interview complete"

        session_status_message = ""
        if session.status == SessionStatus.IN_PROGRESS:
            # V2_LOCKED_DECISIONS: no fixed user-facing question count
            # (runtime-audit BUG-J5). max_turns stays internal.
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
            # Session summary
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
            # Next question
            next_question=next_question,
            next_question_id=None,
            next_turn_type=next_turn_type,
            # Termination
            is_finished=is_finished,
            termination_reason=termination_reason,
            termination_warning=termination_warning,
            # Status
            status_message=status_message,
        )
