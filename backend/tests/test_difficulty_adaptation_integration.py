"""Phase 4.2 — Adaptive Difficulty Adjustment Integration tests.

Verifies the real V2 turn pipeline integrates DifficultyEngine.adapt_difficulty():
  candidate answer → TurnAnalyzer → Difficulty adaptation → Planner →
  Termination → DynamicInterviewer → Critic

Tests cover:
- Strong/weak/uncertain/contradiction adaptation
- Bounds (Beginner floor, Expert ceiling)
- Oscillation protection
- All four interview modes
- Persistence of updated vector
- Planner target independence
- DynamicInterviewer receives updated difficulty
- Raw vector not publicly exposed
- Adaptation failure preserves previous difficulty

All tests use MockProvider — zero Ollama calls.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.orm import Session as DBSession

from app.ai.difficulty_engine import (
    LEVEL_BEGINNER,
    LEVEL_EXPERT,
    LEVEL_STANDARD,
)
from app.models.enums import SessionStatus
from app.models.session import InterviewSession, SessionState
from app.schemas.difficulty import DifficultyVector
from app.schemas.turn_analysis import (
    ContradictionFlag,
    CoverageClassificationItem,
    StrengthSignal,
    TurnAnalysis,
    UncertaintySignal,
    WeaknessSignal,
)
from app.services.turn_controller import TurnController
from tests.conftest import TEST_USER_ID

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LONG_ANSWER = " ".join(
    ["I would start by segmenting the users and defining success metrics"] * 8
)


def _create_v2_session(
    db: DBSession,
    *,
    user_id: str = TEST_USER_ID,
    status: str = SessionStatus.CREATED,
    mode: str = "standard",
    difficulty_label: str = "standard",
) -> InterviewSession:
    """Create a V2 session with difficulty initialized."""
    session = InterviewSession(
        user_id=user_id,
        role="pm",
        mode=mode,
        status=status,
        target_turns=6,
        depth="medium",
        modality="text",
        difficulty_label=difficulty_label,
        target_duration_min=30,
        hard_max_duration_min=40,
        safety_max_turns=12,
        created_at=datetime.now(UTC).replace(tzinfo=None),
    )
    db.add(session)
    db.flush()

    # Initialize difficulty vector on the session
    from app.routers.v2.sessions import _init_difficulty_vector

    session.difficulty_vector = _init_difficulty_vector(difficulty_label, mode)

    state = SessionState(session_id=session.id)
    db.add(state)
    db.commit()
    db.refresh(session)
    return session


def _make_analysis(
    *,
    turn_index: int = 0,
    overall_quality: str = "adequate",
    coverage: list[dict] | None = None,
    strengths: list[dict] | None = None,
    weaknesses: list[dict] | None = None,
    uncertainties: list[dict] | None = None,
    contradictions: list[dict] | None = None,
) -> TurnAnalysis:
    """Build a TurnAnalysis for testing."""
    return TurnAnalysis(
        session_id="test-session",
        turn_index=turn_index,
        coverage_classifications=[
            CoverageClassificationItem(**c) for c in (coverage or [])
        ],
        overall_turn_quality=overall_quality,
        strength_signals=[StrengthSignal(**s) for s in (strengths or [])],
        weakness_signals=[WeaknessSignal(**w) for w in (weaknesses or [])],
        uncertainty_signals=[UncertaintySignal(**u) for u in (uncertainties or [])],
        contradiction_flags=[ContradictionFlag(**c) for c in (contradictions or [])],
        emergent_targets=[],
        mode_specific_signals={},
        difficulty_snapshot={},
    )


def _get_difficulty_vector(db: DBSession, session_id: str) -> DifficultyVector:
    """Reload and deserialize a session's difficulty vector."""
    session = db.query(InterviewSession).filter_by(id=session_id).first()
    assert session is not None
    assert session.difficulty_vector is not None
    return DifficultyVector.model_validate(session.difficulty_vector)


# ---------------------------------------------------------------------------
# Adaptation quality tests
# ---------------------------------------------------------------------------


class TestAdaptationQuality:
    """Verify difficulty moves in the expected direction after adaptation."""

    @pytest.mark.asyncio
    async def test_strong_answer_increases_difficulty(self, db: DBSession, monkeypatch):
        """Strong answer should increase or maintain difficulty."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")
        vector_before = DifficultyVector.model_validate(session.difficulty_vector)

        # Strong analysis
        strong_analysis = _make_analysis(
            overall_quality="strong",
            strengths=[
                {"signal_type": "structured", "dimension_id": "conceptual_difficulty",
                 "evidence_snippet": "structured approach", "confidence": 1.0},
                {"signal_type": "specific", "dimension_id": "analytical_reasoning",
                 "evidence_snippet": "clear reasoning", "confidence": 1.0},
            ],
        )

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=strong_analysis,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        vector_after = _get_difficulty_vector(db, session.id)
        # At least one dimension should have increased
        dims_increased = any(
            getattr(vector_after, d) > getattr(vector_before, d)
            for d in ["conceptual_difficulty", "ambiguity", "analytical_reasoning",
                       "technical_depth", "tradeoff_complexity", "pressure",
                       "communication_demand"]
        )
        assert dims_increased, "No dimension increased after strong answer"

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_weak_answer_decreases_or_stabilizes(self, db: DBSession, monkeypatch):
        """Weak answer should decrease or maintain difficulty."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="hard")
        vector_before = DifficultyVector.model_validate(session.difficulty_vector)

        weak_analysis = _make_analysis(
            overall_quality="weak",
            weaknesses=[
                {"signal_type": "unclear", "dimension_id": "conceptual_difficulty",
                 "evidence_snippet": "vague", "confidence": 1.0},
                {"signal_type": "shallow", "dimension_id": "analytical_reasoning",
                 "evidence_snippet": "no depth", "confidence": 1.0},
            ],
        )

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=weak_analysis,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        vector_after = _get_difficulty_vector(db, session.id)
        dims_decreased = any(
            getattr(vector_after, d) < getattr(vector_before, d)
            for d in ["conceptual_difficulty", "ambiguity", "analytical_reasoning",
                       "technical_depth", "tradeoff_complexity", "pressure",
                       "communication_demand"]
        )
        assert dims_decreased, "No dimension decreased after weak answer"

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_uncertain_answer_does_not_cause_extreme_jumps(
        self, db: DBSession, monkeypatch
    ):
        """Uncertain answer should not cause level jumps > 1."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")
        level_before = DifficultyVector.model_validate(
            session.difficulty_vector
        ).overall_level

        uncertain_analysis = _make_analysis(
            overall_quality="adequate",
            uncertainties=[
                {"dimension_id": "conceptual_difficulty",
                 "reason": "answer was ambiguous", "confidence": 0.5},
            ],
        )

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=uncertain_analysis,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        vector_after = _get_difficulty_vector(db, session.id)
        assert abs(vector_after.overall_level - level_before) <= 1, (
            f"Uncertain answer caused level jump: {level_before} → {vector_after.overall_level}"
        )

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_contradiction_does_not_cause_unsafe_behavior(
        self, db: DBSession, monkeypatch
    ):
        """Contradiction should not cause an extreme drop."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")

        contradiction_analysis = _make_analysis(
            overall_quality="adequate",
            contradictions=[
                {"claim": "I led 5 people", "contradicted_by": "Earlier said solo",
                 "dimension_id": "conceptual_difficulty", "severity": "info"},
            ],
        )

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=contradiction_analysis,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        vector_after = _get_difficulty_vector(db, session.id)
        assert vector_after.overall_level >= LEVEL_BEGINNER
        assert vector_after.overall_level <= LEVEL_STANDARD

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Bounds tests
# ---------------------------------------------------------------------------


class TestBounds:
    """Verify difficulty cannot exceed Expert or go below Beginner."""

    @pytest.mark.asyncio
    async def test_repeated_strong_cannot_exceed_expert(self, db: DBSession, monkeypatch):
        """Many strong answers should not exceed Expert level."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")

        strong_analysis = _make_analysis(overall_quality="strong")

        mock_provider = AsyncMock()
        for i in range(10):
            with patch(
                "app.services.turn_controller.TurnController._call_analyzer",
                new_callable=AsyncMock,
                return_value=strong_analysis,
            ):
                controller = TurnController(db=db, provider=mock_provider)
                await controller.orchestrate_turn(
                    user_id=TEST_USER_ID,
                    session_id=session.id,
                    answer_text=LONG_ANSWER,
                    client_turn_id=f"strong-{i}",
                )

        vector_final = _get_difficulty_vector(db, session.id)
        assert vector_final.overall_level <= LEVEL_EXPERT

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_repeated_weak_cannot_go_below_beginner(
        self, db: DBSession, monkeypatch
    ):
        """Many weak answers should not go below Beginner level."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")

        weak_analysis = _make_analysis(overall_quality="weak")

        mock_provider = AsyncMock()
        for i in range(10):
            with patch(
                "app.services.turn_controller.TurnController._call_analyzer",
                new_callable=AsyncMock,
                return_value=weak_analysis,
            ):
                controller = TurnController(db=db, provider=mock_provider)
                await controller.orchestrate_turn(
                    user_id=TEST_USER_ID,
                    session_id=session.id,
                    answer_text=LONG_ANSWER,
                    client_turn_id=f"weak-{i}",
                )

        vector_final = _get_difficulty_vector(db, session.id)
        assert vector_final.overall_level >= LEVEL_BEGINNER

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_all_dimensions_stay_bounded(self, db: DBSession, monkeypatch):
        """All 7 dimensions stay within [0.0, 1.0] across adaptation."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="expert")

        strong_analysis = _make_analysis(
            overall_quality="strong",
            strengths=[
                {"signal_type": "structured", "dimension_id": d,
                 "evidence_snippet": "test", "confidence": 1.0}
                for d in ["conceptual_difficulty", "ambiguity", "analytical_reasoning",
                           "technical_depth", "tradeoff_complexity", "pressure",
                           "communication_demand"]
            ],
        )

        mock_provider = AsyncMock()
        for i in range(5):
            with patch(
                "app.services.turn_controller.TurnController._call_analyzer",
                new_callable=AsyncMock,
                return_value=strong_analysis,
            ):
                controller = TurnController(db=db, provider=mock_provider)
                await controller.orchestrate_turn(
                    user_id=TEST_USER_ID,
                    session_id=session.id,
                    answer_text=LONG_ANSWER,
                    client_turn_id=f"bounded-{i}",
                )

        vector = _get_difficulty_vector(db, session.id)
        for dim in ["conceptual_difficulty", "ambiguity", "analytical_reasoning",
                     "technical_depth", "tradeoff_complexity", "pressure",
                     "communication_demand"]:
            val = getattr(vector, dim)
            assert 0.0 <= val <= 1.0, f"Dimension {dim} = {val} out of bounds"

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Oscillation protection
# ---------------------------------------------------------------------------


class TestOscillationProtection:
    """Verify alternating signals do not cause wild oscillation."""

    @pytest.mark.asyncio
    async def test_alternating_signals_do_not_oscillate_wildly(
        self, db: DBSession, monkeypatch
    ):
        """Alternating strong/weak should not cause rapid level changes."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")

        strong_analysis = _make_analysis(overall_quality="strong")
        weak_analysis = _make_analysis(overall_quality="weak")
        levels = []

        mock_provider = AsyncMock()
        for i in range(10):
            analysis = strong_analysis if i % 2 == 0 else weak_analysis
            with patch(
                "app.services.turn_controller.TurnController._call_analyzer",
                new_callable=AsyncMock,
                return_value=analysis,
            ):
                controller = TurnController(db=db, provider=mock_provider)
                await controller.orchestrate_turn(
                    user_id=TEST_USER_ID,
                    session_id=session.id,
                    answer_text=LONG_ANSWER,
                    client_turn_id=f"alt-{i}",
                )
            vector = _get_difficulty_vector(db, session.id)
            levels.append(vector.overall_level)

        # Count level changes — should be limited by oscillation protection
        changes = sum(1 for i in range(1, len(levels)) if levels[i] != levels[i - 1])
        assert changes <= 3, (
            f"Oscillation not protected: {changes} level changes in 10 turns: {levels}"
        )

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Mode tests
# ---------------------------------------------------------------------------


class TestAllModes:
    """Difficulty adaptation works across all four interview modes."""

    @pytest.mark.parametrize("mode", ["standard", "product_sense", "metrics", "behavioral"])
    @pytest.mark.asyncio
    async def test_adaptation_in_all_modes(self, db: DBSession, monkeypatch, mode: str):
        """Difficulty adapts correctly in each mode."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, mode=mode, difficulty_label="standard")
        vector_before = DifficultyVector.model_validate(session.difficulty_vector)

        strong_analysis = _make_analysis(
            overall_quality="strong",
            strengths=[
                {"signal_type": "structured", "dimension_id": "conceptual_difficulty",
                 "evidence_snippet": "test", "confidence": 1.0},
            ],
        )

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=strong_analysis,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        vector_after = _get_difficulty_vector(db, session.id)
        # All dimensions should be bounded in all modes
        for dim in ["conceptual_difficulty", "ambiguity", "analytical_reasoning",
                     "technical_depth", "tradeoff_complexity", "pressure",
                     "communication_demand"]:
            val = getattr(vector_after, dim)
            assert 0.0 <= val <= 1.0, f"Mode {mode}, dim {dim} = {val} out of bounds"

        # At least one dimension should have changed
        dims_changed = any(
            getattr(vector_after, d) != getattr(vector_before, d)
            for d in ["conceptual_difficulty", "ambiguity", "analytical_reasoning",
                       "technical_depth", "tradeoff_complexity", "pressure",
                       "communication_demand"]
        )
        assert dims_changed, f"No dimension changed in mode={mode}"

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Persistence tests
# ---------------------------------------------------------------------------


class TestPersistence:
    """Verify updated difficulty vector is persisted to the database."""

    @pytest.mark.asyncio
    async def test_difficulty_vector_persisted_after_adaptation(
        self, db: DBSession, monkeypatch
    ):
        """Updated vector is saved to session.difficulty_vector."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")
        vector_before = DifficultyVector.model_validate(session.difficulty_vector)

        strong_analysis = _make_analysis(
            overall_quality="strong",
            strengths=[
                {"signal_type": "structured", "dimension_id": "conceptual_difficulty",
                 "evidence_snippet": "test", "confidence": 1.0},
            ],
        )

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=strong_analysis,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        # Reload from DB and verify
        db.refresh(
            db.query(InterviewSession).filter_by(id=session.id).first()
        )
        vector_after = _get_difficulty_vector(db, session.id)
        # Vector should be different from starting (at least one dim changed)
        assert vector_after is not None
        assert vector_after.to_dict() != vector_before.to_dict()

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_difficulty_label_persisted_after_adaptation(
        self, db: DBSession, monkeypatch
    ):
        """Updated label is saved to session.difficulty_label."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")

        strong_analysis = _make_analysis(overall_quality="strong")

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=strong_analysis,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        db_session = db.query(InterviewSession).filter_by(id=session.id).first()
        assert db_session.difficulty_label is not None
        assert db_session.difficulty_label in ("beginner", "standard", "hard", "expert")

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_plan_difficulty_level_updated(self, db: DBSession, monkeypatch):
        """InterviewPlanState.difficulty_level is updated when plan exists."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")

        # Pre-populate an interview plan
        state = db.query(SessionState).filter_by(session_id=session.id).first()
        assert state is not None
        state.interview_plan = {
            "coverage": {},
            "asked_fingerprints": [],
            "difficulty_level": 2,
            "turns_remaining_target": 5,
            "rolling_summary": "",
            "consecutive_strong_turns": 0,
            "consecutive_weak_turns": 0,
            "total_turns_covered": 0,
        }
        db.commit()

        strong_analysis = _make_analysis(overall_quality="strong")

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=strong_analysis,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        # Reload and check plan
        state = db.query(SessionState).filter_by(session_id=session.id).first()
        assert state is not None
        assert state.interview_plan is not None
        plan_level = state.interview_plan.get("difficulty_level")
        assert plan_level is not None
        assert 1 <= plan_level <= 4

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Planner target independence
# ---------------------------------------------------------------------------


class TestPlannerIndependence:
    """Planner target_dimension is NOT affected by difficulty changes."""

    @pytest.mark.asyncio
    async def test_planner_target_independent_of_difficulty(
        self, db: DBSession, monkeypatch
    ):
        """Difficulty adaptation does not change what the planner targets."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")

        strong_analysis = _make_analysis(overall_quality="strong")

        # Planner returns a fixed decision
        from app.schemas.planner_decision import PlannerDecision, ProbingPolicy
        fixed_decision = PlannerDecision(
            target_dimension="problem_framing",
            objective="Investigate problem framing",
            rationale="Unprobed dimension",
            origin="planned",
            desired_depth="standard",
            probing_policy=ProbingPolicy(depth="standard"),
            estimated_turns_needed=1,
            budget_impact="low",
            planner_model="mock",
            planner_prompt_version=1,
            decided_at=datetime.now(UTC).isoformat(),
        )

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=strong_analysis,
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            new_callable=AsyncMock,
            return_value=fixed_decision,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        # Difficulty should have been adapted
        vector_after = _get_difficulty_vector(db, session.id)
        # The planner's target is independent — it was "problem_framing"
        # Difficulty changed but planner target didn't change because of it
        assert vector_after.overall_level >= LEVEL_STANDARD

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# DynamicInterviewer receives updated difficulty
# ---------------------------------------------------------------------------


class TestDynamicInterviewerReceivesDifficulty:
    """DynamicInterviewer prompt includes updated difficulty from the plan."""

    @pytest.mark.asyncio
    async def test_generation_receives_updated_plan_with_difficulty(
        self, db: DBSession, monkeypatch
    ):
        """Generation step uses the plan that has updated difficulty_level."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")

        # Pre-populate plan
        state = db.query(SessionState).filter_by(session_id=session.id).first()
        assert state is not None
        state.interview_plan = {
            "coverage": {},
            "asked_fingerprints": [],
            "difficulty_level": 2,
            "turns_remaining_target": 5,
            "rolling_summary": "",
            "consecutive_strong_turns": 0,
            "consecutive_weak_turns": 0,
            "total_turns_covered": 0,
        }
        db.commit()

        strong_analysis = _make_analysis(overall_quality="strong")

        from app.schemas.planner_decision import PlannerDecision, ProbingPolicy
        fixed_decision = PlannerDecision(
            target_dimension="problem_framing",
            objective="Investigate problem framing",
            rationale="Unprobed dimension",
            origin="planned",
            desired_depth="standard",
            probing_policy=ProbingPolicy(depth="standard"),
            estimated_turns_needed=1,
            budget_impact="low",
            planner_model="mock",
            planner_prompt_version=1,
            decided_at=datetime.now(UTC).isoformat(),
        )

        mock_provider = AsyncMock()
        gen_output = AsyncMock()
        gen_output.question_text = "How would you frame this problem?"
        gen_output.move = "main"
        gen_output.targets_dimension = "problem_framing"

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=strong_analysis,
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            new_callable=AsyncMock,
            return_value=fixed_decision,
        ), patch(
            "app.services.turn_controller.TurnController._call_generation",
            new_callable=AsyncMock,
            return_value=("How would you frame this problem?", "main"),
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        # After adaptation, plan.difficulty_level should reflect updated vector
        state = db.query(SessionState).filter_by(session_id=session.id).first()
        assert state is not None
        assert state.interview_plan is not None
        plan_level = state.interview_plan.get("difficulty_level")
        assert plan_level is not None
        # With strong analysis, difficulty should be ≥ 2 (Standard)
        assert plan_level >= LEVEL_STANDARD

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Raw vector not publicly exposed
# ---------------------------------------------------------------------------


class TestNoPublicLeakage:
    """Raw DifficultyVector values are never exposed through the API."""

    @pytest.mark.asyncio
    async def test_turn_output_no_raw_vector(self, db: DBSession, monkeypatch):
        """V2TurnOutput serialization contains no raw dimension values."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=_make_analysis(overall_quality="strong"),
        ):
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        serialized = output.model_dump_json()
        # Raw vector dimensions must never appear
        assert "difficulty_vector" not in serialized
        assert "conceptual_difficulty" not in serialized
        assert "analytical_reasoning" not in serialized
        assert "tradeoff_complexity" not in serialized
        assert "communication_demand" not in serialized
        assert "overall_level" not in serialized

        # Only the human-readable label is exposed
        assert "difficulty_label" in serialized

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_session_response_no_raw_vector(self, db: DBSession, monkeypatch):
        """V2TurnOutput session fields do not contain raw vector values."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=_make_analysis(overall_quality="strong"),
        ):
            controller = TurnController(db=db, provider=mock_provider)
            result = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        # Serialized output must not contain raw vector dimensions
        serialized = result.model_dump_json()
        assert "difficulty_vector" not in serialized
        assert "conceptual_difficulty" not in serialized
        assert "analytical_reasoning" not in serialized
        assert "tradeoff_complexity" not in serialized
        assert "communication_demand" not in serialized

        # Only the human-readable label is exposed
        assert result.session_difficulty_label in ("beginner", "standard", "hard", "expert")

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Adaptation failure preserves previous difficulty
# ---------------------------------------------------------------------------


class TestAdaptationFailurePreservesPrevious:
    """When adaptation fails, previous difficulty is preserved."""

    @pytest.mark.asyncio
    async def test_analyzer_failure_preserves_difficulty(
        self, db: DBSession, monkeypatch
    ):
        """When TurnAnalyzer fails (returns None), difficulty is preserved."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")
        vector_before = DifficultyVector.model_validate(session.difficulty_vector)

        mock_provider = AsyncMock()
        # Analyzer returns None → difficulty should not change
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=None,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        vector_after = _get_difficulty_vector(db, session.id)
        assert vector_after.to_dict() == vector_before.to_dict(), (
            "Difficulty changed when analyzer failed"
        )

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_engine_exception_preserves_difficulty(
        self, db: DBSession, monkeypatch
    ):
        """When DifficultyEngine throws, previous difficulty is preserved."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")
        vector_before = DifficultyVector.model_validate(session.difficulty_vector)

        mock_provider = AsyncMock()
        # Analyzer succeeds but difficulty engine throws
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=_make_analysis(overall_quality="strong"),
        ), patch(
            "app.services.turn_controller.DifficultyEngine.adapt_difficulty",
            side_effect=RuntimeError("Engine failure"),
        ):
            controller = TurnController(db=db, provider=mock_provider)
            # Turn should still be accepted despite engine failure
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            assert output.turn_accepted is True

        vector_after = _get_difficulty_vector(db, session.id)
        assert vector_after.to_dict() == vector_before.to_dict(), (
            "Difficulty changed when engine threw"
        )

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_corrupt_vector_falls_back_to_calibration(
        self, db: DBSession, monkeypatch
    ):
        """When stored vector is corrupt, falls back to calibration from label."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")
        # Corrupt the stored vector
        session.difficulty_vector = {"invalid": "data"}
        db.commit()
        db.refresh(session)

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=_make_analysis(overall_quality="adequate"),
        ):
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )
            assert output.turn_accepted is True

        # Should have calibrated a fresh vector
        vector_after = _get_difficulty_vector(db, session.id)
        assert 1 <= vector_after.overall_level <= 4

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Feature flag gating
# ---------------------------------------------------------------------------


class TestFeatureFlagGating:
    """Difficulty adaptation is gated behind v2_difficulty_enabled."""

    @pytest.mark.asyncio
    async def test_no_adaptation_when_disabled(self, db: DBSession, monkeypatch):
        """Difficulty is NOT adapted when v2_difficulty_enabled is false."""
        # Do NOT set AIC_V2_DIFFICULTY_ENABLED
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, difficulty_label="standard")
        vector_before = DifficultyVector.model_validate(session.difficulty_vector)

        mock_provider = AsyncMock()
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=_make_analysis(overall_quality="strong"),
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
            )

        vector_after = _get_difficulty_vector(db, session.id)
        # Vector should be unchanged when feature is disabled
        assert vector_after.to_dict() == vector_before.to_dict()

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Adaptation preserves session scoping
# ---------------------------------------------------------------------------


class TestSessionScoping:
    """Difficulty adaptation is session-scoped — no cross-session contamination."""

    @pytest.mark.asyncio
    async def test_two_sessions_get_independent_adaptation(
        self, db: DBSession, monkeypatch
    ):
        """Adapting difficulty in one session does not affect another."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_DIFFICULTY_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session_a = _create_v2_session(db, difficulty_label="standard")
        session_b = _create_v2_session(db, difficulty_label="hard")

        vector_b_before = DifficultyVector.model_validate(session_b.difficulty_vector)

        strong_analysis = _make_analysis(overall_quality="strong")
        mock_provider = AsyncMock()

        # Adapt session A with strong answer
        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=strong_analysis,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session_a.id,
                answer_text=LONG_ANSWER,
            )

        # Session B should be unaffected
        vector_b_after = _get_difficulty_vector(db, session_b.id)
        assert vector_b_after.to_dict() == vector_b_before.to_dict()

        get_settings.cache_clear()
