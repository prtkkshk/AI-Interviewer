"""Phase 3.0.1 — TurnController tests.

Covers:
  - Contract: valid input, public output, extra=forbid
  - Orchestration: component call order (TurnAnalyzer → Planner → Generation)
  - Failure: analyzer/planner/generation failures do not block turn submission
  - Feature flag: V2 disabled → V1 unaffected, V2 enabled → Controller invoked
  - User scoping: valid session, cross-user rejection
  - Hidden state: internal outputs never reach public response
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.orm import Session as DBSession

from app.errors import NotFound, SessionAlreadyComplete, TurnAlreadySubmitted
from app.models.enums import SessionStatus
from app.models.session import InterviewSession, SessionState
from app.schemas.turn_controller import V2TurnOutput
from app.services.turn_controller import TurnController
from tests.conftest import OTHER_USER_ID, TEST_USER_ID

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LONG_ANSWER = " ".join(
    ["I would start by segmenting the users and defining success metrics"] * 8
)


def _create_v2_session(
    db: DBSession,
    user_id: str = TEST_USER_ID,
    status: str = SessionStatus.CREATED,
    depth: str = "medium",
) -> InterviewSession:
    """Create a V2 session in the test database."""
    session = InterviewSession(
        user_id=user_id,
        role="pm",
        mode="standard",
        status=status,
        target_turns=6,
        depth=depth,
        modality="text",
        difficulty_label="standard",
        target_duration_min=30,
        hard_max_duration_min=40,
        safety_max_turns=12,
        created_at=datetime.now(UTC).replace(tzinfo=None),
    )
    db.add(session)
    db.flush()  # Flush first to get session.id

    state = SessionState(session_id=session.id)
    db.add(state)
    db.commit()
    db.refresh(session)
    return session


# ---------------------------------------------------------------------------
# Contract tests
# ---------------------------------------------------------------------------


class TestTurnControllerContract:
    """Controller input/output contracts."""

    def test_output_schema_extra_forbid(self):
        """V2TurnOutput uses extra=forbid — no accidental field addition."""
        assert V2TurnOutput.model_config.get("extra") == "forbid"

    def test_output_no_hidden_state_fields(self):
        """V2TurnOutput must not expose any hidden state."""
        # Build a minimal valid output
        output = V2TurnOutput(
            turn_accepted=True,
            turn_index=0,
            session_id="s1",
            session_status="in_progress",
            session_mode="standard",
            session_role="pm",
            session_depth="medium",
            session_difficulty_label="standard",
            session_modality="text",
            session_target_duration_minutes=30,
            session_current_turn_index=0,
            session_total_turns_completed=0,
            session_max_turns=12,
            session_status_message="Turn 1 of 12",
            session_created_at=datetime.now(UTC),
            is_finished=False,
        )
        serialized = output.model_dump_json()
        for hidden in (
            "turn_analysis",
            "planner_decision",
            "critic_result",
            "hidden_root_cause",
            "pushback_state",
            "scenario_state",
            "difficulty_vector",
            "budget",
            "coverage",
            "model_name",
            "prompt_version",
            "cost_usd",
            "retry_count",
        ):
            assert hidden not in serialized, f"Hidden field '{hidden}' leaked in output"

    @pytest.mark.asyncio
    async def test_valid_turn_accepted(self, db: DBSession):
        """Valid turn is accepted and returns turn_accepted=True."""
        session = _create_v2_session(db)
        controller = TurnController(db=db, provider=AsyncMock())
        output = await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text=LONG_ANSWER,
        )
        assert output.turn_accepted is True
        assert output.turn_index == 0

    @pytest.mark.asyncio
    async def test_turn_index_increments(self, db: DBSession):
        """Turn index increments with each submission."""
        session = _create_v2_session(db)
        controller = TurnController(db=db, provider=AsyncMock())

        output1 = await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text=LONG_ANSWER,
        )
        assert output1.turn_index == 0

        output2 = await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text="Second answer with more detail about metrics",
        )
        assert output2.turn_index == 1

    @pytest.mark.asyncio
    async def test_client_turn_id_echoed(self, db: DBSession):
        """Client turn ID is echoed back in the response."""
        session = _create_v2_session(db)
        controller = TurnController(db=db, provider=AsyncMock())
        output = await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text=LONG_ANSWER,
            client_turn_id="ct-001",
        )
        assert output.client_turn_id == "ct-001"


class TestTurnControllerQuestionPersistence:
    """runtime-audit GROUP E: the server is the source of truth for turns.

    Every asked question must be persisted on a SessionTurn row, each candidate
    answer paired with the question it answered, indices contiguous, and no
    answered turn left with a blank question.
    """

    @pytest.mark.asyncio
    async def test_bootstrap_then_answer_pairs_question_with_answer(self, db: DBSession):
        from app.models.session import SessionTurn

        session = _create_v2_session(db)
        controller = TurnController(db=db, provider=AsyncMock())

        # Bootstrap the opening question (empty answer).
        boot = await controller.orchestrate_turn(
            user_id=TEST_USER_ID, session_id=session.id, answer_text=""
        )
        assert boot.next_question

        # Answer it.
        await controller.orchestrate_turn(
            user_id=TEST_USER_ID, session_id=session.id, answer_text=LONG_ANSWER
        )

        rows = (
            db.query(SessionTurn)
            .filter_by(session_id=session.id)
            .order_by(SessionTurn.index)
            .all()
        )
        # Row 0: opening question, now answered. Row 1: next question, pending.
        assert [r.index for r in rows] == [0, 1]
        assert rows[0].question_text and rows[0].question_text.strip()
        assert rows[0].answer_text == LONG_ANSWER
        assert rows[1].question_text and rows[1].question_text.strip()
        assert rows[1].answer_text is None

    @pytest.mark.asyncio
    async def test_no_answered_turn_has_a_blank_question_after_reload(self, db: DBSession):
        from app.models.session import SessionTurn

        session = _create_v2_session(db)
        controller = TurnController(db=db, provider=AsyncMock())

        await controller.orchestrate_turn(
            user_id=TEST_USER_ID, session_id=session.id, answer_text=""
        )
        for _ in range(3):
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID, session_id=session.id, answer_text=LONG_ANSWER
            )

        db.expire_all()  # simulate a fresh read / reload
        rows = (
            db.query(SessionTurn)
            .filter_by(session_id=session.id)
            .order_by(SessionTurn.index)
            .all()
        )
        assert [r.index for r in rows] == list(range(len(rows)))  # contiguous
        for r in rows:
            if r.answer_text:
                assert r.question_text and r.question_text.strip(), (
                    f"turn {r.index} was answered but has a blank question"
                )
        # modality persisted for telemetry (runtime-audit BUG-J1)
        assert all(r.modality for r in rows if r.answer_text)


# ---------------------------------------------------------------------------
# Orchestration tests
# ---------------------------------------------------------------------------


class TestTurnControllerOrchestration:
    """Verify component call order and delegation."""

    @pytest.mark.asyncio
    async def test_analyzer_called_when_enabled(self, db: DBSession, monkeypatch):
        """TurnAnalyzer is called when v2_turn_analyzer_enabled is true."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_analysis = AsyncMock()
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=mock_analysis,
        ) as mock_analyze:
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            mock_analyze.assert_called_once()

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_planner_called_when_enabled_and_analysis_succeeds(
        self, db: DBSession, monkeypatch
    ):
        """Planner is called when v2_planner_enabled and analysis succeeded."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_analysis = AsyncMock()
        mock_planner_result = AsyncMock()
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=mock_analysis,
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            new_callable=AsyncMock,
            return_value=mock_planner_result,
        ) as mock_plan:
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            mock_plan.assert_called_once()

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_planner_not_called_when_analysis_fails(
        self, db: DBSession, monkeypatch
    ):
        """Planner is NOT called when TurnAnalyzer returns None."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=None,
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            new_callable=AsyncMock,
        ) as mock_plan:
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            mock_plan.assert_not_called()

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_generation_called_when_planner_decides(
        self, db: DBSession, monkeypatch
    ):
        """DynamicInterviewer is called when planner produces a decision."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_analysis = AsyncMock()
        mock_planner_result = AsyncMock()
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=mock_analysis,
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            new_callable=AsyncMock,
            return_value=mock_planner_result,
        ), patch(
            "app.services.turn_controller.TurnController._call_generation",
            new_callable=AsyncMock,
            return_value=("What metrics would you track?", "follow_up"),
        ) as mock_gen:
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            mock_gen.assert_called_once()
            assert output.next_question == "What metrics would you track?"
            assert output.next_turn_type == "follow_up"

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_generation_not_called_when_session_finished(
        self, db: DBSession, monkeypatch
    ):
        """DynamicInterviewer is NOT called when session is finished."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        # Create session at max turns
        session = _create_v2_session(db, depth="short")
        session.safety_max_turns = 1  # Only 1 turn allowed
        db.commit()
        db.refresh(session)

        mock_analysis = AsyncMock()
        mock_planner_result = AsyncMock()
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=mock_analysis,
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            new_callable=AsyncMock,
            return_value=mock_planner_result,
        ), patch(
            "app.services.turn_controller.TurnController._call_generation",
            new_callable=AsyncMock,
        ) as mock_gen:
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            mock_gen.assert_not_called()
            assert output.is_finished is True
            assert output.next_question is None

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Failure tests
# ---------------------------------------------------------------------------


class TestTurnControllerFailures:
    """Component failures must not block turn submission."""

    @pytest.mark.asyncio
    async def test_analyzer_failure_turn_still_submitted(self, db: DBSession, monkeypatch):
        """Turn is still submitted when TurnAnalyzer fails."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=None,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            assert output.turn_accepted is True

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_planner_failure_turn_still_submitted(self, db: DBSession, monkeypatch):
        """Turn is still submitted when Planner fails."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=AsyncMock(),
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            new_callable=AsyncMock,
            return_value=None,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            assert output.turn_accepted is True

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_generation_failure_turn_still_submitted(
        self, db: DBSession, monkeypatch
    ):
        """Turn is still submitted when DynamicInterviewer fails."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=AsyncMock(),
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            new_callable=AsyncMock,
            return_value=AsyncMock(),
        ), patch(
            "app.services.turn_controller.TurnController._call_generation",
            new_callable=AsyncMock,
            return_value=None,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            assert output.turn_accepted is True
            assert output.next_question is None

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# User scoping tests
# ---------------------------------------------------------------------------


class TestTurnControllerScoping:
    """User/session scoping must be enforced."""

    @pytest.mark.asyncio
    async def test_valid_session_accepted(self, db: DBSession):
        """Valid session belonging to user is accepted."""
        session = _create_v2_session(db)
        controller = TurnController(db=db, provider=AsyncMock())
        output = await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text=LONG_ANSWER,
        )
        assert output.turn_accepted is True

    @pytest.mark.asyncio
    async def test_cross_user_session_rejected(self, db: DBSession):
        """Session belonging to another user is rejected with NotFound."""
        session = _create_v2_session(db, user_id=OTHER_USER_ID)
        controller = TurnController(db=db, provider=AsyncMock())
        with pytest.raises(NotFound):
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

    @pytest.mark.asyncio
    async def test_nonexistent_session_rejected(self, db: DBSession):
        """Nonexistent session ID is rejected with NotFound."""
        controller = TurnController(db=db, provider=AsyncMock())
        with pytest.raises(NotFound):
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id="nonexistent_session",
                answer_text=LONG_ANSWER,
            )

    @pytest.mark.asyncio
    async def test_finished_session_rejected(self, db: DBSession):
        """Session that is already completed is rejected."""
        session = _create_v2_session(db, status=SessionStatus.COMPLETED)
        controller = TurnController(db=db, provider=AsyncMock())
        with pytest.raises(SessionAlreadyComplete):
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

    @pytest.mark.asyncio
    async def test_paused_session_rejected(self, db: DBSession):
        """Session in the PAUSED state is rejected with a resume-first message."""
        session = _create_v2_session(db, status=SessionStatus.PAUSED)
        controller = TurnController(db=db, provider=AsyncMock())
        with pytest.raises(SessionAlreadyComplete) as exc_info:
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
        assert "paused" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_abandoned_session_rejected(self, db: DBSession):
        """A genuinely ABANDONED session cannot accept turns (BUG-H1/H3)."""
        session = _create_v2_session(db, status=SessionStatus.ABANDONED)
        controller = TurnController(db=db, provider=AsyncMock())
        with pytest.raises(SessionAlreadyComplete) as exc_info:
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
        assert "abandoned" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_evaluating_session_rejected(self, db: DBSession):
        """Session that is evaluating is rejected."""
        session = _create_v2_session(db, status=SessionStatus.EVALUATING)
        controller = TurnController(db=db, provider=AsyncMock())
        with pytest.raises(SessionAlreadyComplete):
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

    @pytest.mark.asyncio
    async def test_evaluated_session_rejected(self, db: DBSession):
        """Session that is evaluated is rejected."""
        session = _create_v2_session(db, status=SessionStatus.EVALUATED)
        controller = TurnController(db=db, provider=AsyncMock())
        with pytest.raises(SessionAlreadyComplete):
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

    @pytest.mark.asyncio
    async def test_duplicate_client_turn_id_rejected(self, db: DBSession):
        """Duplicate client_turn_id is rejected."""
        session = _create_v2_session(db)
        controller = TurnController(db=db, provider=AsyncMock())

        await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text=LONG_ANSWER,
            client_turn_id="dup-001",
        )

        with pytest.raises(TurnAlreadySubmitted):
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
                client_turn_id="dup-001",
            )


# ---------------------------------------------------------------------------
# Hidden state tests
# ---------------------------------------------------------------------------


class TestTurnControllerHiddenState:
    """Internal state must never reach the public output."""

    @pytest.mark.asyncio
    async def test_output_serialization_no_hidden_fields(self, db: DBSession):
        """Serialized output never contains hidden state."""
        session = _create_v2_session(db)
        controller = TurnController(db=db, provider=AsyncMock())
        output = await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text=LONG_ANSWER,
        )
        serialized = output.model_dump_json()
        for hidden in (
            "turn_analysis",
            "planner_decision",
            "critic_result",
            "hidden_root_cause",
            "pushback_state",
            "scenario_state",
            "difficulty_vector",
            "budget",
            "coverage",
            "model_name",
            "prompt_version",
            "cost_usd",
            "analyzer",
            "planner",
            "critic",
            "evaluator",
            "interview_plan",
        ):
            assert hidden not in serialized.lower(), (
                f"Hidden field '{hidden}' leaked in serialized output"
            )

    @pytest.mark.asyncio
    async def test_planner_decision_never_in_output(self, db: DBSession, monkeypatch):
        """PlannerDecision is internal — never appears in public output."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_provider = AsyncMock()

        # Mock planner to return a decision with internal fields
        fake_decision = AsyncMock()
        fake_decision.target_dimension = "problem_framing"
        fake_decision.objective = "test objective"
        fake_decision.rationale = "test rationale"

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=AsyncMock(),
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            new_callable=AsyncMock,
            return_value=fake_decision,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            serialized = output.model_dump_json()
            assert "problem_framing" not in serialized
            assert "test objective" not in serialized
            assert "test rationale" not in serialized

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Feature flag tests
# ---------------------------------------------------------------------------


class TestTurnControllerFeatureFlag:
    """TurnController respects feature flags."""

    @pytest.mark.asyncio
    async def test_no_analyzer_when_disabled(self, db: DBSession, monkeypatch):
        """TurnAnalyzer is NOT called when v2_turn_analyzer_enabled is false."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "false")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
        ) as mock_analyze:
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            mock_analyze.assert_not_called()
        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_no_planner_when_disabled(self, db: DBSession, monkeypatch):
        """Planner is NOT called when v2_planner_enabled is false."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "false")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_planner",
            new_callable=AsyncMock,
        ) as mock_plan:
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            mock_plan.assert_not_called()
        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_no_generation_when_planner_disabled(self, db: DBSession, monkeypatch):
        """DynamicInterviewer is called with planner_decision=None when v2_planner_enabled is false."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "false")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        mock_provider = AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_generation",
            new_callable=AsyncMock,
        ) as mock_gen:
            mock_gen.return_value = ("Next question", "main")
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            mock_gen.assert_called_once()
            assert mock_gen.call_args.kwargs.get("planner_decision") is None
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Session completion tests
# ---------------------------------------------------------------------------


class TestTurnControllerCompletion:
    """Session completion logic."""

    @pytest.mark.asyncio
    async def test_session_completes_at_max_turns(self, db: DBSession):
        """Session status changes to COMPLETED when max_turns reached."""
        session = _create_v2_session(db)
        session.safety_max_turns = 1
        db.commit()
        db.refresh(session)

        controller = TurnController(db=db, provider=AsyncMock())
        output = await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text=LONG_ANSWER,
        )
        assert output.is_finished is True
        assert output.termination_reason == "safety_turn_budget"
        assert output.session_status == "completed"

    @pytest.mark.asyncio
    async def test_session_not_finished_before_max_turns(self, db: DBSession):
        """Session is NOT finished before max_turns is reached."""
        session = _create_v2_session(db)
        session.safety_max_turns = 12
        db.commit()
        db.refresh(session)

        controller = TurnController(db=db, provider=AsyncMock())
        output = await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text=LONG_ANSWER,
        )
        assert output.is_finished is False
        assert output.termination_reason is None
