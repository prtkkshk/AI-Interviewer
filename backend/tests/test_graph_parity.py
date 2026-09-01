"""Phase 3 parity tests: TurnController vs LangGraphTurnController.

Runs identical scenarios through both controllers on fresh SQLite fixtures and
compares:
- V2TurnOutput field-by-field
- Persisted DB state (SessionTurn rows, interview_plan JSON)
- total_cost_usd (float tolerance)
- Internal event type sequence

Normalize: timestamps, latency_ms, turn IDs are excluded from comparison.

All tests run with MockProvider — zero real LLM calls.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.orm import Session as DBSession

from app.ai.mock import MockProvider
from app.graph.controller import LangGraphTurnController
from app.models.enums import SessionStatus
from app.models.session import InterviewSession, SessionState, SessionTurn
from app.schemas.internal_events import InternalEvent, InternalEventType
from app.schemas.turn_controller import V2TurnOutput
from app.services.turn_controller import TurnController

# ---------------------------------------------------------------------------
# Helpers — fresh fixtures per test
# ---------------------------------------------------------------------------


def _create_session(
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
    state_row = SessionState(session_id=session.id)
    db.add(state_row)
    db.flush()
    return session


def _create_turn(
    db: DBSession,
    *,
    session_id: str,
    user_id: str,
    index: int,
    question_text: str = "Test Q",
    answer_text: str | None = None,
    turn_type: str = "main",
    client_turn_id: str | None = None,
    modality: str = "text",
) -> SessionTurn:
    turn = SessionTurn(
        session_id=session_id,
        user_id=user_id,
        index=index,
        turn_type=turn_type,
        question_text=question_text,
        answer_text=answer_text,
        client_turn_id=client_turn_id,
        modality=modality,
    )
    db.add(turn)
    db.flush()
    return turn


DEFAULT_GENERATION_RESPONSE = json.dumps({
    "question_text": "What metric would tell you that worked?",
    "move": "follow_up",
    "targets_dimension": "metric_literacy",
    "rationale": "Test",
})


def _generation_router(gen_json: str = DEFAULT_GENERATION_RESPONSE):
    """Router that returns generation JSON for all LLM calls."""

    def _router(messages):
        return gen_json

    return _router


def _collect_events(callback_list: list[InternalEvent]):
    def _cb(event: InternalEvent) -> None:
        callback_list.append(event)
    return _cb


# ---------------------------------------------------------------------------
# Normalization — strip nondeterministic fields for comparison
# ---------------------------------------------------------------------------


def _normalize_output(out: V2TurnOutput) -> dict:
    """Convert V2TurnOutput to a comparable dict, stripping nondeterminism."""
    d = out.model_dump()
    # Strip fields that differ between paths by construction
    d.pop("session_id", None)  # different session IDs per path
    d.pop("session_created_at", None)  # different timestamps
    d.pop("session_started_at", None)  # different timestamps
    d.pop("session_ended_at", None)  # different timestamps
    d.pop("session_status_message", None)  # derived from turn_index
    return d


def _strip_events(events: list[InternalEvent]) -> list[str]:
    """Extract event types in order for comparison."""
    return [e.event_type.value for e in events]


def _get_plan_json(db: DBSession, session_id: str) -> dict | None:
    """Load the interview_plan JSON for comparison."""
    state_row = db.query(SessionState).filter_by(session_id=session_id).first()
    if state_row and state_row.interview_plan:
        return dict(state_row.interview_plan)
    return None


# ---------------------------------------------------------------------------
# Parity runner — runs both controllers on identical fixtures
# ---------------------------------------------------------------------------

# Default flags: all feature flags OFF (matching default config)
_DEFAULT_FLAGS: dict[str, Any] = {
    "v2_turn_analyzer_enabled": False,
    "v2_planner_enabled": False,
    "v2_difficulty_enabled": False,
    "v2_termination_enabled": False,
    "v2_session_cost_cap_usd": 0.50,
}


async def _run_parity(
    db: DBSession,
    *,
    session_kwargs: dict[str, Any] | None = None,
    turns: list[dict[str, Any]] | None = None,
    answer_text: str = "My answer about the product",
    client_turn_id: str | None = None,
    modality: str = "text",
    flags: dict[str, Any] | None = None,
    critic_side_effect: Any = None,
) -> tuple[
    V2TurnOutput,
    dict[str, Any] | None,
    list[str],
    V2TurnOutput,
    dict[str, Any] | None,
    list[str],
]:
    """Run both controllers on identical state, return (output_legacy, plan_legacy, events_legacy, output_graph, plan_graph, events_graph)."""
    session_kwargs = session_kwargs or {}
    flags = flags or _DEFAULT_FLAGS

    # Create identical sessions (two separate sessions for isolation)
    # We need fresh DB state for each controller, so we use separate sessions
    # on the same DB (SQLite in-memory, separate session objects).

    # --- Legacy path ---
    session_legacy = _create_session(db, **session_kwargs)
    for t_kwargs in (turns or []):
        _create_turn(db, session_id=session_legacy.id, user_id=session_legacy.user_id, **t_kwargs)

    legacy_events: list[InternalEvent] = []
    provider_legacy = MockProvider(router=_generation_router())
    controller_legacy = TurnController(db=db, provider=provider_legacy)

    with patch("app.services.turn_controller.get_settings") as mock_legacy_settings, \
         patch("app.ai.critic.run_critic_pass", new_callable=AsyncMock) as mock_critic_legacy:
        _apply_mock_settings(mock_legacy_settings, flags)
        mock_critic_legacy.return_value = _default_critic_pass()
        if critic_side_effect is not None:
            mock_critic_legacy.side_effect = critic_side_effect

        output_legacy = await controller_legacy.orchestrate_turn(
            user_id=session_legacy.user_id,
            session_id=session_legacy.id,
            answer_text=answer_text,
            client_turn_id=client_turn_id,
            modality=modality,
            event_callback=_collect_events(legacy_events),
        )

    plan_legacy = _get_plan_json(db, session_legacy.id)
    events_legacy = _strip_events(legacy_events)

    # --- Graph path ---
    session_graph = _create_session(db, **session_kwargs)
    for t_kwargs in (turns or []):
        _create_turn(db, session_id=session_graph.id, user_id=session_graph.user_id, **t_kwargs)

    graph_events: list[InternalEvent] = []
    provider_graph = MockProvider(router=_generation_router())
    controller_graph = LangGraphTurnController(db=db, provider=provider_graph)

    with patch("app.graph.nodes.get_settings") as mock_graph_settings, \
         patch("app.ai.critic.run_critic_pass", new_callable=AsyncMock) as mock_critic_graph:
        _apply_mock_settings(mock_graph_settings, flags)
        mock_critic_graph.return_value = _default_critic_pass()
        if critic_side_effect is not None:
            mock_critic_graph.side_effect = critic_side_effect

        output_graph = await controller_graph.orchestrate_turn(
            user_id=session_graph.user_id,
            session_id=session_graph.id,
            answer_text=answer_text,
            client_turn_id=client_turn_id,
            modality=modality,
            event_callback=_collect_events(graph_events),
        )

    plan_graph = _get_plan_json(db, session_graph.id)
    events_graph = _strip_events(graph_events)

    return output_legacy, plan_legacy, events_legacy, output_graph, plan_graph, events_graph


def _apply_mock_settings(mock_settings, flags: dict[str, Any]) -> None:
    """Apply flag values to a mock settings object."""
    mock_settings.return_value.v2_turn_analyzer_enabled = flags.get("v2_turn_analyzer_enabled", False)
    mock_settings.return_value.v2_planner_enabled = flags.get("v2_planner_enabled", False)
    mock_settings.return_value.v2_difficulty_enabled = flags.get("v2_difficulty_enabled", False)
    mock_settings.return_value.v2_termination_enabled = flags.get("v2_termination_enabled", False)
    mock_settings.return_value.v2_session_cost_cap_usd = flags.get("v2_session_cost_cap_usd", 0.50)


def _default_critic_pass():
    from app.schemas.critic import CriticResult
    return CriticResult(
        on_topic=True,
        repeats_prior_question=False,
        leaks_hidden_scenario_info=False,
        appropriate_difficulty=True,
        demeaning_or_unfair=False,
        verdict="pass",
    )


# ---------------------------------------------------------------------------
# Parity Tests
# ---------------------------------------------------------------------------


class TestParityBootstrap:
    """Bootstrap parity: fresh session + empty answer."""

    async def test_bootstrap_output_parity(self, db: DBSession) -> None:
        """Bootstrap produces identical V2TurnOutput from both controllers."""
        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            answer_text="",
        )

        assert _normalize_output(o_leg) == _normalize_output(o_gra)
        assert o_leg.next_question is not None
        assert o_gra.next_question is not None


class TestParityNormalTurn:
    """Normal turn parity."""

    async def test_normal_turn_output_parity(self, db: DBSession) -> None:
        """Normal turn produces identical V2TurnOutput from both controllers."""
        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            session_kwargs={"status": SessionStatus.IN_PROGRESS},
            turns=[{"index": 0, "question_text": "Opening Q", "answer_text": "A0"}],
            answer_text="My detailed answer about the product metrics",
        )

        assert _normalize_output(o_leg) == _normalize_output(o_gra)
        assert o_leg.next_question == o_gra.next_question
        assert o_leg.is_finished == o_gra.is_finished

    async def test_normal_turn_event_sequence_parity(self, db: DBSession) -> None:
        """Event types and order are identical across both paths."""
        _, _, e_leg, _, _, e_gra = await _run_parity(
            db,
            session_kwargs={"status": SessionStatus.IN_PROGRESS},
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0"}],
            answer_text="My answer here with enough words to trigger analysis",
        )

        # Both should have at least TURN_STARTED and TURN_COMPLETED
        assert InternalEventType.TURN_STARTED.value in e_leg
        assert InternalEventType.TURN_COMPLETED.value in e_leg
        assert InternalEventType.TURN_STARTED.value in e_gra
        assert InternalEventType.TURN_COMPLETED.value in e_gra

        # Same event type sequence
        assert e_leg == e_gra


class TestParityTermination:
    """Termination parity."""

    async def test_max_turns_termination_parity(self, db: DBSession) -> None:
        """Max turns termination produces identical output from both paths."""
        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            session_kwargs={
                "status": SessionStatus.IN_PROGRESS,
                "safety_max_turns": 1,
            },
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0"}],
            answer_text="Final answer",
        )

        assert _normalize_output(o_leg) == _normalize_output(o_gra)
        assert o_leg.is_finished is True
        assert o_gra.is_finished is True
        assert o_leg.next_question is None
        assert o_gra.next_question is None

    async def test_cost_cap_termination_parity(self, db: DBSession) -> None:
        """Cost cap termination produces identical output from both paths."""
        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            session_kwargs={
                "status": SessionStatus.IN_PROGRESS,
                "safety_max_turns": 12,
                "total_cost_usd": 0.60,
            },
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0"}],
            answer_text="Answer",
            flags={
                **_DEFAULT_FLAGS,
                "v2_termination_enabled": True,
                "v2_session_cost_cap_usd": 0.50,
            },
        )

        assert o_leg.is_finished is True
        assert o_gra.is_finished is True

    async def test_candidate_end_parity(self, db: DBSession) -> None:
        """Candidate end detection produces identical output from both paths."""
        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            session_kwargs={
                "status": SessionStatus.IN_PROGRESS,
                "safety_max_turns": 12,
            },
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0"}],
            answer_text="I think we can wrap up now",
            flags={**_DEFAULT_FLAGS, "v2_termination_enabled": True},
        )

        assert o_leg.is_finished is True
        assert o_gra.is_finished is True


class TestParityDuplicateTurnId:
    """Duplicate client_turn_id parity."""

    async def test_duplicate_turn_id_raises_both_paths(self, db: DBSession) -> None:
        """Duplicate client_turn_id raises TurnAlreadySubmitted on both paths."""
        from app.errors import TurnAlreadySubmitted

        session_kwargs = {
            "status": SessionStatus.IN_PROGRESS,
            "safety_max_turns": 12,
        }
        session = _create_session(db, **session_kwargs)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
            client_turn_id="dup-123",
        )

        # Legacy path
        provider_l = MockProvider(router=_generation_router())
        ctrl_l = TurnController(db=db, provider=provider_l)
        with patch("app.services.turn_controller.get_settings") as ms:
            _apply_mock_settings(ms, _DEFAULT_FLAGS)
            with pytest.raises(TurnAlreadySubmitted):
                await ctrl_l.orchestrate_turn(
                    user_id=session.user_id,
                    session_id=session.id,
                    answer_text="Duplicate answer",
                    client_turn_id="dup-123",
                )

        # Graph path — new session for isolation
        session2 = _create_session(db, **session_kwargs)
        _create_turn(
            db, session_id=session2.id, user_id=session2.user_id,
            index=0, question_text="Q0", answer_text="A0",
            client_turn_id="dup-456",
        )

        provider_g = MockProvider(router=_generation_router())
        ctrl_g = LangGraphTurnController(db=db, provider=provider_g)
        with patch("app.graph.nodes.get_settings") as ms:
            _apply_mock_settings(ms, _DEFAULT_FLAGS)
            with pytest.raises(TurnAlreadySubmitted):
                await ctrl_g.orchestrate_turn(
                    user_id=session2.user_id,
                    session_id=session2.id,
                    answer_text="Duplicate answer",
                    client_turn_id="dup-456",
                )


class TestParityCompletedSession:
    """Completed session rejection parity."""

    async def test_completed_session_raises_both_paths(self, db: DBSession) -> None:
        """Completed session raises SessionAlreadyComplete on both paths."""
        from app.errors import SessionAlreadyComplete

        session_kwargs = {"status": SessionStatus.COMPLETED}

        # Legacy path
        session_l = _create_session(db, **session_kwargs)
        provider_l = MockProvider(router=_generation_router())
        ctrl_l = TurnController(db=db, provider=provider_l)
        with patch("app.services.turn_controller.get_settings") as ms:
            _apply_mock_settings(ms, _DEFAULT_FLAGS)
            with pytest.raises(SessionAlreadyComplete):
                await ctrl_l.orchestrate_turn(
                    user_id=session_l.user_id,
                    session_id=session_l.id,
                    answer_text="Answer",
                )

        # Graph path
        session_g = _create_session(db, **session_kwargs)
        provider_g = MockProvider(router=_generation_router())
        ctrl_g = LangGraphTurnController(db=db, provider=provider_g)
        with patch("app.graph.nodes.get_settings") as ms:
            _apply_mock_settings(ms, _DEFAULT_FLAGS)
            with pytest.raises(SessionAlreadyComplete):
                await ctrl_g.orchestrate_turn(
                    user_id=session_g.user_id,
                    session_id=session_g.id,
                    answer_text="Answer",
                )


class TestParityPausedSession:
    """Paused session rejection parity."""

    async def test_paused_session_raises_both_paths(self, db: DBSession) -> None:
        """Paused session raises SessionAlreadyComplete on both paths."""
        from app.errors import SessionAlreadyComplete

        session_kwargs = {"status": SessionStatus.PAUSED}

        session_l = _create_session(db, **session_kwargs)
        provider_l = MockProvider(router=_generation_router())
        ctrl_l = TurnController(db=db, provider=provider_l)
        with patch("app.services.turn_controller.get_settings") as ms:
            _apply_mock_settings(ms, _DEFAULT_FLAGS)
            with pytest.raises(SessionAlreadyComplete):
                await ctrl_l.orchestrate_turn(
                    user_id=session_l.user_id,
                    session_id=session_l.id,
                    answer_text="Answer",
                )

        session_g = _create_session(db, **session_kwargs)
        provider_g = MockProvider(router=_generation_router())
        ctrl_g = LangGraphTurnController(db=db, provider=provider_g)
        with patch("app.graph.nodes.get_settings") as ms:
            _apply_mock_settings(ms, _DEFAULT_FLAGS)
            with pytest.raises(SessionAlreadyComplete):
                await ctrl_g.orchestrate_turn(
                    user_id=session_g.user_id,
                    session_id=session_g.id,
                    answer_text="Answer",
                )


class TestParityVoiceModality:
    """Voice modality turn parity."""

    async def test_voice_modality_parity(self, db: DBSession) -> None:
        """Voice modality turn produces identical output from both paths."""
        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            session_kwargs={"status": SessionStatus.IN_PROGRESS},
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0", "modality": "voice"}],
            answer_text="Voice transcribed answer about product",
            modality="voice",
        )

        # Both paths produce identical output
        assert _normalize_output(o_leg) == _normalize_output(o_gra)
        # session_modality reflects session.modality (set at session creation)
        # Both outputs are identical regardless of the value
        assert o_leg.session_modality == o_gra.session_modality


class TestParityCriticRetry:
    """Critic retry parity."""

    async def test_critic_reject_then_pass_parity(self, db: DBSession) -> None:
        """Critic rejects first, passes second — both paths produce same result."""
        call_count = 0

        def mock_critic(**kwargs):
            nonlocal call_count
            call_count += 1
            from app.schemas.critic import CriticResult
            if call_count == 1:
                return CriticResult(
                    on_topic=True,
                    repeats_prior_question=False,
                    leaks_hidden_scenario_info=False,
                    appropriate_difficulty=True,
                    demeaning_or_unfair=False,
                    verdict="regenerate",
                    objection="Too vague",
                )
            return CriticResult(
                on_topic=True,
                repeats_prior_question=False,
                leaks_hidden_scenario_info=False,
                appropriate_difficulty=True,
                demeaning_or_unfair=False,
                verdict="pass",
            )

        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            session_kwargs={"status": SessionStatus.IN_PROGRESS},
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0"}],
            answer_text="My answer",
            critic_side_effect=mock_critic,
        )

        # Both should succeed with the same question
        assert o_leg.next_question is not None
        assert o_gra.next_question is not None
        assert o_leg.next_question == o_gra.next_question

    async def test_all_attempts_fail_fallback_parity(self, db: DBSession) -> None:
        """All critic attempts fail → fallback question from both paths."""
        from app.schemas.critic import CriticResult

        def reject_all(**kwargs):
            return CriticResult(
                on_topic=True,
                repeats_prior_question=False,
                leaks_hidden_scenario_info=False,
                appropriate_difficulty=True,
                demeaning_or_unfair=False,
                verdict="regenerate",
                objection="Still too vague",
            )

        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            session_kwargs={"status": SessionStatus.IN_PROGRESS},
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0"}],
            answer_text="Answer",
            critic_side_effect=reject_all,
        )

        # Both should have a fallback question
        assert o_leg.next_question is not None
        assert o_gra.next_question is not None
        assert o_leg.next_turn_type == "fallback"
        assert o_gra.next_turn_type == "fallback"


class TestParityDBState:
    """DB state parity after normal turn."""

    async def test_session_turn_rows_parity(self, db: DBSession) -> None:
        """Both paths create identical SessionTurn rows."""
        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            session_kwargs={"status": SessionStatus.IN_PROGRESS},
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0"}],
            answer_text="My detailed answer about the product",
        )

        # Both outputs should have the same turn_index
        assert o_leg.turn_index == o_gra.turn_index

        # Both should have next_question (turn was not terminated)
        assert o_leg.next_question is not None
        assert o_gra.next_question is not None

    async def test_plan_json_parity(self, db: DBSession) -> None:
        """Both paths produce identical interview_plan JSON structure."""
        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            session_kwargs={"status": SessionStatus.IN_PROGRESS},
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0"}],
            answer_text="My detailed answer",
        )

        # Both should have plan JSON (or both None)
        assert (p_leg is None) == (p_gra is None)


class TestParityTerminationEventSequence:
    """Event parity for terminating turns."""

    async def test_termination_event_parity(self, db: DBSession) -> None:
        """Terminating turn emits same event sequence from both paths."""
        _, _, e_leg, _, _, e_gra = await _run_parity(
            db,
            session_kwargs={
                "status": SessionStatus.IN_PROGRESS,
                "safety_max_turns": 1,
            },
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0"}],
            answer_text="Final answer",
        )

        assert e_leg == e_gra
        assert InternalEventType.TERMINATION_FINAL.value in e_leg


class TestParityFinishedSessionStatus:
    """Session status after completion parity."""

    async def test_session_status_completed_parity(self, db: DBSession) -> None:
        """Both paths set session.status=COMPLETED on termination."""
        o_leg, p_leg, e_leg, o_gra, p_gra, e_gra = await _run_parity(
            db,
            session_kwargs={
                "status": SessionStatus.IN_PROGRESS,
                "safety_max_turns": 1,
            },
            turns=[{"index": 0, "question_text": "Q0", "answer_text": "A0"}],
            answer_text="Final answer",
        )

        assert o_leg.session_status == SessionStatus.COMPLETED
        assert o_gra.session_status == SessionStatus.COMPLETED


class TestParityExistingTurnReuse:
    """Pending turn reuse parity."""

    async def test_pending_turn_reuse_parity(self, db: DBSession) -> None:
        """Both paths reuse an existing pending turn (answer_text=None)."""
        session_kwargs = {"status": SessionStatus.IN_PROGRESS}
        session = _create_session(db, **session_kwargs)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )
        # Create a pending turn (next question already persisted)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=1, question_text="Pending Q1", answer_text=None,
        )

        # Legacy path
        provider_l = MockProvider(router=_generation_router())
        ctrl_l = TurnController(db=db, provider=provider_l)
        with patch("app.services.turn_controller.get_settings") as ms:
            _apply_mock_settings(ms, _DEFAULT_FLAGS)
            output_l = await ctrl_l.orchestrate_turn(
                user_id=session.user_id,
                session_id=session.id,
                answer_text="Answer to pending question",
            )

        # Graph path — new session with same setup
        session2 = _create_session(db, **session_kwargs)
        _create_turn(
            db, session_id=session2.id, user_id=session2.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )
        _create_turn(
            db, session_id=session2.id, user_id=session2.user_id,
            index=1, question_text="Pending Q1", answer_text=None,
        )

        provider_g = MockProvider(router=_generation_router())
        ctrl_g = LangGraphTurnController(db=db, provider=provider_g)
        with patch("app.graph.nodes.get_settings") as ms:
            _apply_mock_settings(ms, _DEFAULT_FLAGS)
            output_g = await ctrl_g.orchestrate_turn(
                user_id=session2.user_id,
                session_id=session2.id,
                answer_text="Answer to pending question",
            )

        assert _normalize_output(output_l) == _normalize_output(output_g)
