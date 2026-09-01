"""Per-node unit tests for the LangGraph interview-turn graph nodes.

Tests invoke node functions directly (not through the compiled graph) to
isolate each node's behavior. Uses existing db/provider fixtures from conftest.
"""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.orm import Session as DBSession

from app.ai.mock import MockProvider
from app.errors import NotFound, SessionAlreadyComplete, TurnAlreadySubmitted
from app.graph.nodes import (
    _warning_message,
    analyze_answer,
    check_termination,
    fallback_question,
    finalize_termination,
    load_validate_session,
    persist_turn,
    record_fingerprint,
    resolve_turn,
    update_budget,
    update_difficulty,
    validate_question,
)
from app.graph.state import TurnGraphState
from app.models.enums import SessionStatus
from app.models.session import InterviewSession, SessionState, SessionTurn
from app.schemas.internal_events import InternalEvent, InternalEventType
from app.schemas.interview_plan import InterviewPlanState

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_session(
    db: DBSession,
    *,
    user_id: str = "test-user-000000000000000000000",
    role: str = "pm",
    mode: str = "product_sense",
    status: str = SessionStatus.CREATED,
    depth: str = "medium",
    safety_max_turns: int = 12,
    total_cost_usd: float = 0.0,
) -> InterviewSession:
    """Create a test interview session."""
    session = InterviewSession(
        user_id=user_id,
        role=role,
        mode=mode,
        status=status,
        depth=depth,
        safety_max_turns=safety_max_turns,
        total_cost_usd=total_cost_usd,
        target_turns=6,
    )
    db.add(session)
    db.flush()
    # Create SessionState
    state_row = SessionState(session_id=session.id)
    db.add(state_row)
    db.flush()
    return session


def _make_turn(
    db: DBSession,
    *,
    session_id: str,
    user_id: str,
    index: int,
    question_text: str = "Test question",
    answer_text: str | None = None,
    turn_type: str = "main",
    client_turn_id: str | None = None,
) -> SessionTurn:
    """Create a test session turn."""
    turn = SessionTurn(
        session_id=session_id,
        user_id=user_id,
        index=index,
        turn_type=turn_type,
        question_text=question_text,
        answer_text=answer_text,
        client_turn_id=client_turn_id,
    )
    db.add(turn)
    db.flush()
    return turn


def _make_state(
    db: DBSession,
    session: InterviewSession,
    *,
    answer_text: str = "",
    client_turn_id: str | None = None,
    modality: str = "text",
    provider: MockProvider | None = None,
    event_callback: Any = None,
    turn: SessionTurn | None = None,
) -> TurnGraphState:
    """Build a TurnGraphState dict for testing."""
    from app.ai.mock import MockProvider as MP

    if provider is None:
        provider = MP()

    return {
        "user_id": session.user_id,
        "session_id": session.id,
        "answer_text": answer_text,
        "client_turn_id": client_turn_id,
        "modality": modality,
        "db": db,
        "provider": provider,
        "event_callback": event_callback,
        "session": session,
        "turn": turn,
    }


def _collect_events(callback_list: list[InternalEvent]) -> Any:
    """Create an event callback that appends to a list."""
    def _cb(event: InternalEvent) -> None:
        callback_list.append(event)
    return _cb


# ---------------------------------------------------------------------------
# Tests: load_validate_session
# ---------------------------------------------------------------------------


class TestLoadValidateSession:
    """Node 1: session loading and validation."""

    async def test_missing_session_raises_not_found(self, db: DBSession) -> None:
        """Non-existent session_id → NotFound."""
        state = _make_state(
            db,
            _make_session(db),
        )
        state["session_id"] = "nonexistent-session"
        with pytest.raises(NotFound):
            await load_validate_session(state)

    async def test_completed_session_raises(self, db: DBSession) -> None:
        """COMPLETED session → SessionAlreadyComplete."""
        session = _make_session(db, status=SessionStatus.COMPLETED)
        state = _make_state(db, session)
        with pytest.raises(SessionAlreadyComplete, match="already finished"):
            await load_validate_session(state)

    async def test_evaluating_session_raises(self, db: DBSession) -> None:
        """EVALUATING session → SessionAlreadyComplete."""
        session = _make_session(db, status=SessionStatus.EVALUATING)
        state = _make_state(db, session)
        with pytest.raises(SessionAlreadyComplete, match="already finished"):
            await load_validate_session(state)

    async def test_evaluated_session_raises(self, db: DBSession) -> None:
        """EVALUATED session → SessionAlreadyComplete."""
        session = _make_session(db, status=SessionStatus.EVALUATED)
        state = _make_state(db, session)
        with pytest.raises(SessionAlreadyComplete, match="already finished"):
            await load_validate_session(state)

    async def test_paused_session_raises(self, db: DBSession) -> None:
        """PAUSED session → SessionAlreadyComplete with resume message."""
        session = _make_session(db, status=SessionStatus.PAUSED)
        state = _make_state(db, session)
        with pytest.raises(SessionAlreadyComplete, match="paused"):
            await load_validate_session(state)

    async def test_abandoned_session_raises(self, db: DBSession) -> None:
        """ABANDONED session → SessionAlreadyComplete."""
        session = _make_session(db, status=SessionStatus.ABANDONED)
        state = _make_state(db, session)
        with pytest.raises(SessionAlreadyComplete, match="abandoned"):
            await load_validate_session(state)

    async def test_bootstrap_detection_fresh_session(self, db: DBSession) -> None:
        """Fresh session + empty answer → is_bootstrap=True."""
        session = _make_session(db)
        state = _make_state(db, session, answer_text="")
        result = await load_validate_session(state)
        assert result["is_bootstrap"] is True
        assert result["session"] is session
        assert result["max_turns"] == 12

    async def test_bootstrap_detection_unanswered_turn_0(self, db: DBSession) -> None:
        """Session with unanswered turn 0 + empty answer → is_bootstrap=True."""
        session = _make_session(db)
        _make_turn(db, session_id=session.id, user_id=session.user_id,
                    index=0, question_text="Opening", answer_text=None)
        state = _make_state(db, session, answer_text="")
        result = await load_validate_session(state)
        assert result["is_bootstrap"] is True

    async def test_normal_turn_not_bootstrap(self, db: DBSession) -> None:
        """Session with an answered turn + non-empty answer → is_bootstrap=False."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        _make_turn(db, session_id=session.id, user_id=session.user_id,
                    index=0, question_text="Q0", answer_text="Answer 0")
        state = _make_state(db, session, answer_text="My answer here")
        result = await load_validate_session(state)
        assert result["is_bootstrap"] is False

    async def test_wrong_user_raises_not_found(self, db: DBSession) -> None:
        """Session belongs to different user → NotFound."""
        session = _make_session(db)
        state = _make_state(db, session)
        state["user_id"] = "wrong-user-000000000000000000000"
        with pytest.raises(NotFound):
            await load_validate_session(state)


# ---------------------------------------------------------------------------
# Tests: resolve_turn
# ---------------------------------------------------------------------------


class TestResolveTurn:
    """Node 4: turn resolution."""

    async def test_duplicate_client_turn_id_raises(self, db: DBSession) -> None:
        """Duplicate client_turn_id with existing answer → TurnAlreadySubmitted."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        _make_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, answer_text="Previous answer", question_text="Q0",
        )
        # Create an existing turn at index 1 with client_turn_id that has an answer
        _make_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=1, question_text="Q1", answer_text="existing answer",
            client_turn_id="dup-123",
        )
        state = _make_state(db, session, client_turn_id="dup-123", answer_text="new answer")
        with pytest.raises(TurnAlreadySubmitted):
            await resolve_turn(state)

    async def test_pending_turn_reuse(self, db: DBSession) -> None:
        """Reuse open pending turn (answer_text=None)."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        pending = _make_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=1, question_text="Q1", answer_text=None,
        )
        state = _make_state(db, session, answer_text="My answer")
        result = await resolve_turn(state)
        assert result["turn"].id == pending.id
        assert result["turn_index"] == 1
        assert result["turn"].answer_text == "My answer"

    async def test_new_turn_creation(self, db: DBSession) -> None:
        """No pending turn → create new SessionTurn."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        _make_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="Answer 0",
        )
        state = _make_state(db, session, answer_text="My new answer")
        result = await resolve_turn(state)
        assert result["turn_index"] == 1
        assert result["turn"].answer_text == "My new answer"

    async def test_turn_started_event_emitted(self, db: DBSession) -> None:
        """TurnStartedEvent is emitted."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        _make_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="Answer 0",
        )
        events: list[InternalEvent] = []
        state = _make_state(db, session, answer_text="Answer",
                           event_callback=_collect_events(events))
        await resolve_turn(state)
        started_events = [e for e in events if e.event_type == InternalEventType.TURN_STARTED]
        assert len(started_events) == 1

    async def test_answered_count(self, db: DBSession) -> None:
        """answered_count reflects turns with answers."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        _make_turn(db, session_id=session.id, user_id=session.user_id,
                    index=0, question_text="Q0", answer_text="A0")
        _make_turn(db, session_id=session.id, user_id=session.user_id,
                    index=1, question_text="Q1", answer_text=None)  # pending
        state = _make_state(db, session, answer_text="A1")
        result = await resolve_turn(state)
        # After resolve: turn 0 has answer, pending turn 1 now has answer = 2 answered
        assert result["answered_count"] >= 1


# ---------------------------------------------------------------------------
# Tests: analyze_answer
# ---------------------------------------------------------------------------


class TestAnalyzeAnswer:
    """Node 5: turn analyzer."""

    async def test_feature_flag_disabled(self, db: DBSession) -> None:
        """Analyzer disabled → analysis=None."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        turn = _make_turn(db, session_id=session.id, user_id=session.user_id,
                          index=1, question_text="Q1", answer_text="A1")
        state = _make_state(db, session, answer_text="A long answer with many words here", turn=turn)
        state["turn_index"] = 1
        result = await analyze_answer(state)
        assert result["analysis"] is None

    async def test_answer_too_short(self, db: DBSession) -> None:
        """Answer < 15 words → analysis=None (even if analyzer enabled)."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        turn = _make_turn(db, session_id=session.id, user_id=session.user_id,
                          index=1, question_text="Q1", answer_text="Short")
        with patch("app.graph.nodes.get_settings") as mock_settings:
            mock_settings.return_value.v2_turn_analyzer_enabled = True
            state = _make_state(db, session, answer_text="Short answer", turn=turn)
            state["turn_index"] = 1
            result = await analyze_answer(state)
            assert result["analysis"] is None

    async def test_provider_failure_returns_none(self, db: DBSession) -> None:
        """Provider exception → analysis=None (fail-soft)."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        turn = _make_turn(db, session_id=session.id, user_id=session.user_id,
                          index=1, question_text="Q1", answer_text="A long enough answer")
        with patch("app.graph.nodes.get_settings") as mock_settings:
            mock_settings.return_value.v2_turn_analyzer_enabled = True
            with patch(
                "app.services.turn_analyzer_service.run_turn_analysis",
                new_callable=AsyncMock,
                side_effect=RuntimeError("Provider down"),
            ):
                state = _make_state(
                    db, session,
                    answer_text="This is a long answer with more than fifteen words in it",
                    turn=turn,
                )
                state["turn_index"] = 1
                result = await analyze_answer(state)
                assert result["analysis"] is None


# ---------------------------------------------------------------------------
# Tests: update_difficulty
# ---------------------------------------------------------------------------


class TestUpdateDifficulty:
    """Node 7: difficulty engine."""

    async def test_disabled_no_op(self, db: DBSession) -> None:
        """Difficulty disabled → no-op."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        state = _make_state(db, session)
        result = await update_difficulty(state)
        assert result == {}

    async def test_no_analysis_no_op(self, db: DBSession) -> None:
        """No analysis present → no-op even if enabled."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        with patch("app.graph.nodes.get_settings") as mock_settings:
            mock_settings.return_value.v2_difficulty_enabled = True
            state = _make_state(db, session)
            state["analysis"] = None
            result = await update_difficulty(state)
            assert result == {}

    async def test_engine_failure_preserves_previous(self, db: DBSession) -> None:
        """Engine failure → preserves previous difficulty, no exception."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        from app.schemas.turn_analysis import TurnAnalysis
        analysis = TurnAnalysis(
            session_id=session.id,
            turn_index=1,
            coverage_classifications=[],
            overall_turn_quality="adequate",
        )
        with patch("app.graph.nodes.get_settings") as mock_settings:
            mock_settings.return_value.v2_difficulty_enabled = True
            with patch(
                "app.graph.nodes.DifficultyEngine.adapt_difficulty",
                side_effect=RuntimeError("Engine failed"),
            ):
                state = _make_state(db, session)
                state["analysis"] = analysis
                # Should not raise
                result = await update_difficulty(state)
                assert result == {}


# ---------------------------------------------------------------------------
# Tests: update_budget
# ---------------------------------------------------------------------------


class TestUpdateBudget:
    """Node 8: budget update."""

    async def test_normal_update(self, db: DBSession) -> None:
        """Normal budget update returns a budget."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        _make_turn(db, session_id=session.id, user_id=session.user_id,
                    index=0, question_text="Q0", answer_text="A0")
        state = _make_state(db, session, answer_text="A1")
        state["turn_index"] = 1
        result = await update_budget(state)
        assert "budget" in result
        assert result["budget"].elapsed_turns >= 1

    async def test_fallback_on_exception(self, db: DBSession) -> None:
        """Budget service failure → synthetic fallback budget."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        _make_turn(db, session_id=session.id, user_id=session.user_id,
                    index=0, question_text="Q0", answer_text="A0")
        with patch(
            "app.services.budget_service.update_budget_after_turn",
            side_effect=RuntimeError("Budget failed"),
        ):
            state = _make_state(db, session, answer_text="A1")
            state["turn_index"] = 1
            result = await update_budget(state)
            assert "budget" in result
            assert result["budget"].elapsed_turns >= 1


# ---------------------------------------------------------------------------
# Tests: check_termination
# ---------------------------------------------------------------------------


class TestCheckTermination:
    """Node 10: termination evaluation."""

    async def test_termination_disabled_legacy_fallback(self, db: DBSession) -> None:
        """Termination disabled → legacy answered_count >= max_turns check."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS, safety_max_turns=3)
        state = _make_state(db, session)
        state["turn_index"] = 3
        state["answered_count"] = 3
        state["max_turns"] = 3
        with patch("app.graph.nodes.get_settings") as mock_settings:
            mock_settings.return_value.v2_termination_enabled = False
            mock_settings.return_value.v2_session_cost_cap_usd = 0.50
            result = await check_termination(state)
            assert result["is_finished"] is True
            assert result["termination_reason"] == "safety_turn_budget"

    async def test_not_finished(self, db: DBSession) -> None:
        """Termination disabled, under max → not finished."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS, safety_max_turns=12)
        state = _make_state(db, session)
        state["turn_index"] = 1
        state["answered_count"] = 1
        state["max_turns"] = 12
        with patch("app.graph.nodes.get_settings") as mock_settings:
            mock_settings.return_value.v2_termination_enabled = False
            mock_settings.return_value.v2_session_cost_cap_usd = 0.50
            result = await check_termination(state)
            assert result["is_finished"] is False


# ---------------------------------------------------------------------------
# Tests: validate_question
# ---------------------------------------------------------------------------


class TestValidateQuestion:
    """Node 14: question validation."""

    async def test_critic_failure_accepts_question(self, db: DBSession) -> None:
        """Critic system failure → accept question (verdict=pass)."""

        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        plan = InterviewPlanState()
        state = _make_state(db, session)
        state["plan"] = plan
        state["proposed_question"] = "Test question"
        state["attempt"] = 1
        state["next_turn_index"] = 1
        state["asked_questions"] = []
        with patch(
            "app.ai.critic.run_critic_pass",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Critic LLM down"),
        ):
            result = await validate_question(state)
            assert result["validation_status"] == "pass"

    async def test_duplicate_skips_critic(self, db: DBSession) -> None:
        """Duplicate question → regenerate without LLM critic call."""
        from app.schemas.interview_plan import QuestionFingerprint

        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        plan = InterviewPlanState(
            asked_fingerprints=[
                QuestionFingerprint(turn_index=0, question_text="Existing question")
            ]
        )
        provider = MockProvider()

        async def mock_duplicate(q, fps, prov):
            # Simulate duplicate detection
            return True, 0.95, fps[0]

        state = _make_state(db, session, provider=provider)
        state["plan"] = plan
        state["proposed_question"] = "Existing question"  # same as fingerprint
        state["attempt"] = 1
        state["next_turn_index"] = 1
        state["asked_questions"] = ["Existing question"]
        with patch(
            "app.services.dedup_service.check_question_duplicate",
            new_callable=AsyncMock,
            side_effect=mock_duplicate,
        ):
            result = await validate_question(state)
            assert result["validation_status"] == "regenerate"


# ---------------------------------------------------------------------------
# Tests: fallback_question
# ---------------------------------------------------------------------------


class TestFallbackQuestion:
    """Node 16: fallback question selection."""

    async def test_emits_events(self, db: DBSession) -> None:
        """Fallback emits GenerationFailedEvent + FallbackEvent."""

        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        plan = InterviewPlanState()
        events: list[InternalEvent] = []
        state = _make_state(
            db, session,
            event_callback=_collect_events(events),
        )
        state["plan"] = plan
        state["next_turn_index"] = 1
        state["attempt"] = 3
        state["asked_questions"] = []
        result = await fallback_question(state)
        assert "next_question" in result
        assert result["next_turn_type"] == "fallback"
        event_types = [e.event_type for e in events]
        assert InternalEventType.GENERATION_FAILED in event_types
        assert InternalEventType.FALLBACK in event_types


# ---------------------------------------------------------------------------
# Tests: finalize_termination
# ---------------------------------------------------------------------------


class TestFinalizeTermination:
    """Node 11: session completion."""

    async def test_sets_session_completed(self, db: DBSession) -> None:
        """finalize_termination sets session.status=COMPLETED."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        events: list[InternalEvent] = []
        state = _make_state(
            db, session,
            event_callback=_collect_events(events),
        )
        state["turn_index"] = 3
        state["answered_count"] = 3
        state["termination_reason"] = "user_ended"
        await finalize_termination(state)
        assert session.status == SessionStatus.COMPLETED
        assert session.termination_reason == "user_ended"
        assert session.ended_at is not None
        term_events = [e for e in events if e.event_type == InternalEventType.TERMINATION_FINAL]
        assert len(term_events) == 1


# ---------------------------------------------------------------------------
# Tests: persist_turn
# ---------------------------------------------------------------------------


class TestPersistTurn:
    """Node 18: commit + output assembly."""

    async def test_builds_output(self, db: DBSession) -> None:
        """persist_turn commits and returns output."""
        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        turn = _make_turn(db, session_id=session.id, user_id=session.user_id,
                          index=0, question_text="Q0", answer_text="A0")
        events: list[InternalEvent] = []
        state = _make_state(
            db, session,
            answer_text="A0",
            event_callback=_collect_events(events),
        )
        state["turn"] = turn
        state["turn_index"] = 0
        state["is_finished"] = False
        state["max_turns"] = 12
        state["next_question"] = "Next Q"
        state["next_turn_type"] = "main"
        result = await persist_turn(state)
        assert "output" in result
        assert result["output"].next_question == "Next Q"
        assert result["output"].is_finished is False
        turn_events = [e for e in events if e.event_type == InternalEventType.TURN_COMPLETED]
        assert len(turn_events) == 1


# ---------------------------------------------------------------------------
# Tests: record_fingerprint
# ---------------------------------------------------------------------------


class TestRecordFingerprint:
    """Node 15: fingerprint recording."""

    async def test_records_and_emits(self, db: DBSession) -> None:
        """record_fingerprint persists fingerprint and emits GenerationCompleteEvent."""

        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        plan = InterviewPlanState()
        events: list[InternalEvent] = []
        state = _make_state(
            db, session,
            event_callback=_collect_events(events),
        )
        state["plan"] = plan
        state["next_turn_index"] = 1
        state["proposed_question"] = "What metric..."
        state["proposed_move"] = "follow_up"
        state["attempt"] = 1
        state["gen_start_time"] = time.perf_counter() - 1.0
        result = await record_fingerprint(state)
        assert result["next_question"] == "What metric..."
        assert result["next_turn_type"] == "follow_up"
        gen_events = [e for e in events if e.event_type == InternalEventType.GENERATION_COMPLETE]
        assert len(gen_events) == 1


# ---------------------------------------------------------------------------
# Tests: warning_message
# ---------------------------------------------------------------------------


class TestWarningMessage:
    """Warning message mapping."""

    def test_known_reasons(self) -> None:
        msg = _warning_message("target_duration_reached")
        assert "target duration" in msg.lower()

    def test_unknown_reason_empty(self) -> None:
        msg = _warning_message("unknown_reason")
        assert msg == ""


# ---------------------------------------------------------------------------
# Tests: hidden state security
# ---------------------------------------------------------------------------


class TestHiddenStateSecurity:
    """Verify hidden root cause is never in graph state."""

    async def test_hidden_root_cause_not_in_graph_state(self, db: DBSession) -> None:
        """validate_question fetches hidden_root_cause locally, never writes to state."""

        session = _make_session(db, status=SessionStatus.IN_PROGRESS)
        plan = InterviewPlanState()

        # Create a mock scenario with hidden_root_cause
        mock_scenario = type(
            "Scenario", (), {"hidden_root_cause": "SECRET ROOT CAUSE"
        })()

        state = _make_state(db, session)
        state["plan"] = plan
        state["proposed_question"] = "Test question"
        state["attempt"] = 1
        state["next_turn_index"] = 1
        state["asked_questions"] = []

        with patch(
            "app.services.scenario_service.get_scenario",
            return_value=mock_scenario,
        ), patch(
            "app.ai.critic.run_critic_pass",
            new_callable=AsyncMock,
            return_value=type("CR", (), {
                "verdict": "pass",
                "objection": "",
                "on_topic": True,
                "repeats_prior_question": False,
                "leaks_hidden_scenario_info": False,
                "appropriate_difficulty": True,
                "demeaning_or_unfair": False,
            })(),
        ):
            result = await validate_question(state)

        # hidden_root_cause must NOT be in the returned dict (i.e. not in graph state)
        assert "hidden_root_cause" not in result
        # It should not appear anywhere in state keys
        all_keys = set(result.keys())
        assert "hidden_root_cause" not in all_keys
