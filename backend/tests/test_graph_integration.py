"""Full graph integration tests for the LangGraph interview-turn pipeline.

Tests complete graph executions through InterviewGraph.ainvoke() using
MockProvider and existing DB fixtures. No real LLM calls.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, patch

from sqlalchemy.orm import Session as DBSession

from app.ai.mock import MockProvider
from app.graph.build import InterviewGraph
from app.graph.state import TurnGraphState
from app.models.enums import SessionStatus
from app.models.session import InterviewSession, SessionState, SessionTurn
from app.schemas.critic import CriticResult
from app.schemas.internal_events import InternalEvent, InternalEventType
from app.schemas.turn_controller import V2TurnOutput

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

DEFAULT_GENERATION_RESPONSE = json.dumps({
    "question_text": "What metric would tell you that worked?",
    "move": "follow_up",
    "targets_dimension": "metric_literacy",
    "rationale": "Test",
})

DEFAULT_CRITIC_PASS = CriticResult(
    on_topic=True,
    repeats_prior_question=False,
    leaks_hidden_scenario_info=False,
    appropriate_difficulty=True,
    demeaning_or_unfair=False,
    planner_alignment=True,
    probing_policy_alignment=True,
    objection="",
    verdict="pass",
)


def _generation_router(gen_json: str = DEFAULT_GENERATION_RESPONSE):
    """Router that returns generation JSON for all LLM calls."""

    def _router(messages):
        return gen_json

    return _router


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


def _collect_events(callback_list: list[InternalEvent]) -> Any:
    def _cb(event: InternalEvent) -> None:
        callback_list.append(event)
    return _cb


def _build_initial_state(
    db: DBSession,
    session: InterviewSession,
    *,
    answer_text: str = "",
    client_turn_id: str | None = None,
    modality: str = "text",
    provider: MockProvider | None = None,
    event_callback: Any = None,
) -> TurnGraphState:
    if provider is None:
        provider = MockProvider(router=_generation_router())
    return {
        "user_id": session.user_id,
        "session_id": session.id,
        "answer_text": answer_text,
        "client_turn_id": client_turn_id,
        "modality": modality,
        "db": db,
        "provider": provider,
        "event_callback": event_callback,
    }


async def _invoke_graph(
    state: TurnGraphState,
    *,
    feature_flags: dict[str, bool] | None = None,
    critic_side_effect: Any = None,
) -> dict[str, Any]:
    """Invoke the graph with optional feature flag and critic overrides."""
    flags = {
        "v2_turn_analyzer_enabled": False,
        "v2_planner_enabled": False,
        "v2_difficulty_enabled": False,
        "v2_termination_enabled": False,
    }
    if feature_flags:
        flags.update(feature_flags)

    critic_kwargs: dict[str, Any] = {"new_callable": AsyncMock}
    if critic_side_effect is not None:
        critic_kwargs["side_effect"] = critic_side_effect
    else:
        critic_kwargs["return_value"] = DEFAULT_CRITIC_PASS

    with patch("app.graph.nodes.get_settings") as mock_settings, \
         patch("app.ai.critic.run_critic_pass", **critic_kwargs):
        mock_settings.return_value.v2_turn_analyzer_enabled = flags["v2_turn_analyzer_enabled"]
        mock_settings.return_value.v2_planner_enabled = flags["v2_planner_enabled"]
        mock_settings.return_value.v2_difficulty_enabled = flags["v2_difficulty_enabled"]
        mock_settings.return_value.v2_termination_enabled = flags["v2_termination_enabled"]
        mock_settings.return_value.v2_session_cost_cap_usd = 0.50
        result = await InterviewGraph.ainvoke(state, config={"recursion_limit": 25})
    return result


# -----------------------------------------------------------------------
# Tests: Bootstrap
# -----------------------------------------------------------------------


class TestGraphBootstrap:
    """Full graph bootstrap path."""

    async def test_bootstrap_returns_opening_question(self, db: DBSession) -> None:
        """Fresh session + empty answer → opening question + output."""
        session = _create_session(db)
        gen_json = json.dumps({
            "question_text": "Tell me about yourself",
            "move": "opening",
            "targets_dimension": "problem_framing",
            "rationale": "Opening",
        })
        provider = MockProvider(router=lambda msgs: gen_json)
        state = _build_initial_state(
            db, session, answer_text="", provider=provider,
        )
        result = await _invoke_graph(state)
        assert "output" in result
        output = V2TurnOutput.model_validate(result["output"])
        assert output.next_question is not None
        assert output.is_finished is False
        assert session.status == SessionStatus.IN_PROGRESS

    async def test_bootstrap_fallback_on_generation_failure(
        self, db: DBSession
    ) -> None:
        """Bootstrap generation failure → fallback bank question."""
        session = _create_session(db)

        def failing_router(msgs):
            raise RuntimeError("LLM down")

        provider = MockProvider(router=failing_router)
        state = _build_initial_state(
            db, session, answer_text="", provider=provider,
        )
        result = await _invoke_graph(state)
        assert "output" in result
        output = V2TurnOutput.model_validate(result["output"])
        assert output.next_question is not None
        assert len(output.next_question) > 0


# -----------------------------------------------------------------------
# Tests: Normal Turn
# -----------------------------------------------------------------------


class TestGraphNormalTurn:
    """Full graph normal turn path."""

    async def test_normal_turn_completes(self, db: DBSession) -> None:
        """Normal turn with answer → generates next question."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Opening Q", answer_text="My answer",
        )
        provider = MockProvider(router=_generation_router())
        events: list[InternalEvent] = []
        state = _build_initial_state(
            db, session, answer_text="My answer to the question about metrics",
            provider=provider, event_callback=_collect_events(events),
        )
        result = await _invoke_graph(state)
        assert "output" in result
        output = V2TurnOutput.model_validate(result["output"])
        assert output.next_question is not None
        assert output.is_finished is False
        started_events = [e for e in events if e.event_type == InternalEventType.TURN_STARTED]
        assert len(started_events) >= 1
        completed_events = [e for e in events if e.event_type == InternalEventType.TURN_COMPLETED]
        assert len(completed_events) >= 1

    async def test_normal_turn_turn_type_is_follow_up(self, db: DBSession) -> None:
        """Generated question has turn_type from the generation output."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )
        gen_json = json.dumps({
            "question_text": "Follow-up question",
            "move": "follow_up",
            "targets_dimension": "tradeoff_awareness",
            "rationale": "Deepen",
        })
        provider = MockProvider(router=_generation_router(gen_json))
        state = _build_initial_state(
            db, session, answer_text="My answer here",
            provider=provider,
        )
        result = await _invoke_graph(state)
        output = V2TurnOutput.model_validate(result["output"])
        assert output.next_turn_type == "follow_up"
        assert output.next_question == "Follow-up question"


# -----------------------------------------------------------------------
# Tests: Terminating Turn
# -----------------------------------------------------------------------


class TestGraphTerminatingTurn:
    """Full graph with termination."""

    async def test_max_turn_termination(self, db: DBSession) -> None:
        """Reached max_turns → session completes, is_finished=True."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS, safety_max_turns=2)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=1, question_text="Q1", answer_text="A1",
        )
        provider = MockProvider()
        state = _build_initial_state(
            db, session, answer_text="My third answer",
            provider=provider,
        )
        result = await _invoke_graph(state)
        output = V2TurnOutput.model_validate(result["output"])
        assert output.is_finished is True
        assert output.next_question is None
        assert session.status == SessionStatus.COMPLETED

    async def test_candidate_end_detection(self, db: DBSession) -> None:
        """Candidate says 'I want to end' → session completes."""
        session = _create_session(
            db, status=SessionStatus.IN_PROGRESS, safety_max_turns=12,
        )
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )
        provider = MockProvider()
        state = _build_initial_state(
            db, session,
            answer_text="I think we can wrap up now",
            provider=provider,
        )
        result = await _invoke_graph(
            state,
            feature_flags={"v2_termination_enabled": True},
        )
        output = V2TurnOutput.model_validate(result["output"])
        assert output.is_finished is True

    async def test_cost_cap_termination(self, db: DBSession) -> None:
        """Session cost >= cap → terminate."""
        session = _create_session(
            db, status=SessionStatus.IN_PROGRESS,
            safety_max_turns=12, total_cost_usd=0.60,
        )
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )
        provider = MockProvider()
        state = _build_initial_state(
            db, session, answer_text="Answer",
            provider=provider,
        )
        result = await _invoke_graph(
            state,
            feature_flags={"v2_termination_enabled": True},
        )
        output = V2TurnOutput.model_validate(result["output"])
        assert output.is_finished is True

    async def test_terminated_turn_has_output(self, db: DBSession) -> None:
        """Terminating turn produces a valid output with termination info."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS, safety_max_turns=1)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )
        provider = MockProvider()
        state = _build_initial_state(
            db, session, answer_text="Final answer",
            provider=provider,
        )
        result = await _invoke_graph(state)
        output = V2TurnOutput.model_validate(result["output"])
        assert output.turn_accepted is True
        assert output.is_finished is True
        assert output.session_status == SessionStatus.COMPLETED


# -----------------------------------------------------------------------
# Tests: Generation Retry and Fallback
# -----------------------------------------------------------------------


class TestGraphGenerationRetry:
    """Generation retry cycle and fallback."""

    async def test_critic_reject_then_pass(self, db: DBSession) -> None:
        """Critic rejects first attempt, passes second → question accepted."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )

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

        provider = MockProvider(router=_generation_router())
        state = _build_initial_state(
            db, session, answer_text="My answer about metrics",
            provider=provider,
        )
        result = await _invoke_graph(state, critic_side_effect=mock_critic)

        output = V2TurnOutput.model_validate(result["output"])
        assert output.next_question is not None

    async def test_three_failed_attempts_fallback(self, db: DBSession) -> None:
        """Three critic rejections → fallback question."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )

        def mock_critic_reject(**kwargs):
            from app.schemas.critic import CriticResult
            return CriticResult(
                on_topic=True,
                repeats_prior_question=False,
                leaks_hidden_scenario_info=False,
                appropriate_difficulty=True,
                demeaning_or_unfair=False,
                verdict="regenerate",
                objection="Still too vague",
            )

        provider = MockProvider(router=_generation_router())
        state = _build_initial_state(
            db, session, answer_text="Answer",
            provider=provider,
        )
        result = await _invoke_graph(state, critic_side_effect=mock_critic_reject)

        output = V2TurnOutput.model_validate(result["output"])
        assert output.next_question is not None
        assert output.next_turn_type == "fallback"

    async def test_generation_exception_fallback(self, db: DBSession) -> None:
        """Generation exception → fallback question."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )

        provider = MockProvider()
        state = _build_initial_state(
            db, session, answer_text="Answer",
            provider=provider,
        )
        with patch(
            "app.ai.dynamic_interviewer.generate_question",
            new_callable=AsyncMock,
            side_effect=RuntimeError("LLM exploded"),
        ):
            result = await _invoke_graph(state)

        output = V2TurnOutput.model_validate(result["output"])
        assert output.next_question is not None
        assert output.next_turn_type == "fallback"

    async def test_critic_failure_accepts_question(self, db: DBSession) -> None:
        """Critic system failure → question accepted (verdict=pass)."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )

        provider = MockProvider(router=_generation_router())
        state = _build_initial_state(
            db, session, answer_text="Answer",
            provider=provider,
        )
        async def critic_error(**kwargs):
            raise RuntimeError("Critic service down")

        result = await _invoke_graph(state, critic_side_effect=critic_error)

        output = V2TurnOutput.model_validate(result["output"])
        assert output.next_question == "What metric would tell you that worked?"


# -----------------------------------------------------------------------
# Tests: Bootstrap Idempotency
# -----------------------------------------------------------------------


class TestGraphBootstrapIdempotency:
    """Bootstrap idempotency guard."""

    async def test_existing_turn_0_returned(self, db: DBSession) -> None:
        """If turn 0 already exists, bootstrap returns it without generating."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Existing opening question",
            answer_text=None,
        )
        provider = MockProvider()
        state = _build_initial_state(
            db, session, answer_text="", provider=provider,
        )
        result = await _invoke_graph(state)
        output = V2TurnOutput.model_validate(result["output"])
        assert output.next_question == "Existing opening question"


# -----------------------------------------------------------------------
# Tests: Output Contract
# -----------------------------------------------------------------------


class TestGraphOutputContract:
    """Verify V2TurnOutput is always valid and candidate-safe."""

    async def test_output_always_valid(self, db: DBSession) -> None:
        """Output is always a valid V2TurnOutput."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )
        provider = MockProvider(router=_generation_router())
        state = _build_initial_state(
            db, session, answer_text="Answer",
            provider=provider,
        )
        result = await _invoke_graph(state)
        output = V2TurnOutput.model_validate(result["output"])
        assert output.turn_accepted is True
        assert output.session_id == session.id
        assert output.turn_index >= 0

    async def test_no_hidden_fields_in_output(self, db: DBSession) -> None:
        """V2TurnOutput forbids extra fields — no hidden state leaks."""
        session = _create_session(db, status=SessionStatus.IN_PROGRESS)
        _create_turn(
            db, session_id=session.id, user_id=session.user_id,
            index=0, question_text="Q0", answer_text="A0",
        )
        provider = MockProvider(router=_generation_router())
        state = _build_initial_state(
            db, session, answer_text="Answer",
            provider=provider,
        )
        result = await _invoke_graph(state)
        output = V2TurnOutput.model_validate(result["output"])
        output_dict = output.model_dump()
        forbidden_keys = {
            "hidden_root_cause", "scenario_state", "pushback_state",
            "follow_up_queue", "guardrail_counters",
        }
        for key in forbidden_keys:
            assert key not in output_dict, f"Hidden field {key!r} leaked into output"
