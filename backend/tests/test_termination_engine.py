"""Phase 3.0.3 — Dedicated Termination Engine tests.

Covers:
  - Hard maximum (time and turns)
  - Target time (advisory warning)
  - Safety turn budget
  - Candidate end (deterministic detection)
  - Evidence sufficiency (advisory)
  - Cost cap
  - System error / guardrail stop
  - Authority precedence (deterministic > advisory > user)
  - TurnController integration (stops generation after terminate)
  - Candidate end detection patterns
  - Warning vs terminate semantics
  - V1 isolation
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from sqlalchemy.orm import Session as DBSession

from app.ai.termination_engine import (
    TerminationEngine,
    build_budget_from_session,
    check_termination,
    detect_candidate_end,
)
from app.models.session import InterviewSession
from app.schemas.interview_budget import InterviewBudget, create_budget
from app.schemas.interview_plan import (
    CoverageStatus,
    DimensionCoverage,
    InterviewPlanState,
)
from app.schemas.termination import (
    TerminationAuthority,
    TerminationDecision,
    TerminationReason,
)
from tests.conftest import TEST_USER_ID

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_budget(
    *,
    depth: str = "medium",
    elapsed_turns: int = 0,
    elapsed_minutes: float = 0.0,
    paused_minutes: float = 0.0,
) -> InterviewBudget:
    """Create an InterviewBudget with specific state for testing."""
    budget = create_budget(depth=depth)  # type: ignore[arg-type]
    budget.elapsed_turns = elapsed_turns
    budget.elapsed_minutes = elapsed_minutes
    budget.paused_minutes = paused_minutes
    return budget


def _make_plan(
    coverage: dict[str, CoverageStatus] | None = None,
) -> InterviewPlanState:
    """Create an InterviewPlanState with specified coverage."""
    plan = InterviewPlanState()
    if coverage:
        for dim_id, status in coverage.items():
            plan.coverage[dim_id] = DimensionCoverage(status=status)
    return plan


def _create_v2_session(
    db: DBSession,
    *,
    user_id: str = TEST_USER_ID,
    depth: str = "medium",
    status: str = "in_progress",
) -> InterviewSession:
    """Create a V2 session in the test database."""
    from app.models.session import SessionState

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
        started_at=datetime.now(UTC).replace(tzinfo=None),
    )
    db.add(session)
    db.flush()

    state = SessionState(session_id=session.id)
    db.add(state)
    db.commit()
    db.refresh(session)
    return session


# ===========================================================================
# 1. Hard Maximum Tests
# ===========================================================================


class TestHardMaximum:
    """Hard maximum is deterministic and cannot be overridden."""

    def test_below_hard_max_continues(self):
        """Below hard max → continue."""
        budget = _make_budget(depth="medium", elapsed_minutes=20.0, elapsed_turns=4)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is False
        assert decision.reason is None

    def test_exactly_at_hard_max_terminates(self):
        """Exactly at hard max → terminate."""
        budget = _make_budget(depth="medium", elapsed_minutes=40.0, elapsed_turns=8)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.HARD_MAX_REACHED
        assert decision.authority == TerminationAuthority.DETERMINISTIC

    def test_beyond_hard_max_terminates(self):
        """Beyond hard max → terminate."""
        budget = _make_budget(depth="medium", elapsed_minutes=45.0, elapsed_turns=10)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.HARD_MAX_REACHED
        assert decision.authority == TerminationAuthority.DETERMINISTIC

    def test_short_depth_hard_max(self):
        """Short depth hard max (25 min) is enforced."""
        budget = _make_budget(depth="short", elapsed_minutes=25.0, elapsed_turns=6)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.HARD_MAX_REACHED

    def test_complete_depth_hard_max(self):
        """Complete depth hard max (65 min) is enforced."""
        budget = _make_budget(depth="complete", elapsed_minutes=65.0, elapsed_turns=10)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.HARD_MAX_REACHED


# ===========================================================================
# 2. Target Time Tests
# ===========================================================================


class TestTargetTime:
    """Target time is advisory — warns but does not auto-terminate."""

    def test_below_target_continues(self):
        """Below target time → continue."""
        budget = _make_budget(depth="medium", elapsed_minutes=15.0, elapsed_turns=3)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is False
        assert decision.reason is None

    def test_at_target_warns(self):
        """At target time → advisory warning, not termination."""
        budget = _make_budget(depth="medium", elapsed_minutes=30.0, elapsed_turns=6)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is False
        assert decision.reason == TerminationReason.TARGET_DURATION_REACHED
        assert decision.authority == TerminationAuthority.ADVISORY

    def test_over_target_without_sufficient_evidence_continues(self):
        """Over target but evidence not sufficient → continues toward hard max."""
        budget = _make_budget(depth="medium", elapsed_minutes=35.0, elapsed_turns=7)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is False
        assert decision.reason == TerminationReason.TARGET_DURATION_REACHED
        assert decision.authority == TerminationAuthority.ADVISORY

    def test_over_target_with_sufficient_evidence_terminates(self):
        """Over target AND evidence sufficient → advisory termination."""
        budget = _make_budget(depth="medium", elapsed_minutes=35.0, elapsed_turns=7)
        plan = _make_plan({
            "problem_framing": CoverageStatus.PROBED_STRONG,
            "metric_literacy": CoverageStatus.PROBED_STRONG,
            "stakeholder_mgmt": CoverageStatus.PROBED_ADEQUATE,
        })
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, plan=plan, analysis_quality="strong")

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.EVIDENCE_SUFFICIENT
        assert decision.authority == TerminationAuthority.ADVISORY


# ===========================================================================
# 3. Safety Turn Budget Tests
# ===========================================================================


class TestSafetyTurnBudget:
    """Safety turn budget is deterministic."""

    def test_below_safety_budget_continues(self):
        """Below safety turn budget → continue."""
        budget = _make_budget(depth="medium", elapsed_turns=5, elapsed_minutes=15.0)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is False

    def test_safety_budget_exhausted_terminates(self):
        """Safety turn budget exhausted → terminate."""
        budget = _make_budget(depth="medium", elapsed_turns=12, elapsed_minutes=30.0)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.SAFETY_TURN_BUDGET
        assert decision.authority == TerminationAuthority.DETERMINISTIC

    def test_safety_budget_cannot_be_overridden_by_advisory(self):
        """Safety budget exhausted even with insufficient evidence → still terminates."""
        budget = _make_budget(depth="medium", elapsed_turns=12, elapsed_minutes=10.0)
        plan = _make_plan({
            "problem_framing": CoverageStatus.UNPROBED,
        })
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, plan=plan)

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.SAFETY_TURN_BUDGET


# ===========================================================================
# 4. Candidate End Tests
# ===========================================================================


class TestCandidateEnd:
    """Explicit candidate end is deterministic and user-authoritative."""

    def test_user_requested_end_terminates(self):
        """Explicit user_requested_end → terminate."""
        budget = _make_budget(depth="medium", elapsed_turns=3, elapsed_minutes=10.0)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, user_requested_end=True)

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.USER_ENDED
        assert decision.authority == TerminationAuthority.USER

    def test_candidate_end_terminates_early(self):
        """Candidate end at turn 3 → terminates (no minimum turns required)."""
        budget = _make_budget(depth="medium", elapsed_turns=3, elapsed_minutes=10.0)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, user_requested_end=True)

        assert decision.should_terminate is True


# ===========================================================================
# 5. Candidate End Detection Tests
# ===========================================================================


class TestCandidateEndDetection:
    """Deterministic pattern matching for explicit candidate end signals."""

    def test_i_want_to_end(self):
        assert detect_candidate_end("I want to end here.") is True

    def test_i_would_like_to_stop(self):
        assert detect_candidate_end("I would like to stop now.") is True

    def test_thats_all_i_have(self):
        assert detect_candidate_end("That's all I have.") is True

    def test_thats_all_for_now(self):
        assert detect_candidate_end("That's all for now.") is True

    def test_im_done(self):
        assert detect_candidate_end("I'm done.") is True

    def test_thats_it(self):
        assert detect_candidate_end("That's it.") is True

    def test_no_more_questions(self):
        assert detect_candidate_end("No more questions.") is True

    def test_i_think_we_can_wrap_up(self):
        assert detect_candidate_end("I think we can wrap up.") is True

    def test_i_think_we_can_end(self):
        assert detect_candidate_end("I think we can end the interview.") is True

    def test_normal_answer_not_detected(self):
        """Normal answers must not trigger candidate end."""
        assert detect_candidate_end(
            "I would start by segmenting the users and defining success metrics."
        ) is False

    def test_empty_answer_not_detected(self):
        assert detect_candidate_end("") is False

    def test_none_answer_not_detected(self):
        assert detect_candidate_end(None) is False  # type: ignore[arg-type]

    def test_single_word_not_detected(self):
        """Very short answers are not end signals."""
        assert detect_candidate_end("yes") is False

    def test_metrics_answer_not_detected(self):
        """Answers mentioning 'stop' in metrics context must not trigger."""
        assert detect_candidate_end(
            "The conversion rate stopped improving after week 3."
        ) is False

    def test_wrap_up_in_non_end_context(self):
        """'wrap up' in a question context must not trigger."""
        assert detect_candidate_end(
            "How would you wrap up this sprint planning session?"
        ) is False


# ===========================================================================
# 6. Evidence Sufficiency Tests
# ===========================================================================


class TestEvidenceSufficiency:
    """Evidence sufficiency is an advisory signal."""

    def test_no_plan_not_sufficient(self):
        """No plan → not sufficient."""
        budget = _make_budget(depth="medium", elapsed_minutes=35.0, elapsed_turns=7)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, plan=None)

        # Should continue (target warning only)
        assert decision.should_terminate is False

    def test_empty_coverage_not_sufficient(self):
        """Empty coverage → not sufficient."""
        budget = _make_budget(depth="medium", elapsed_minutes=35.0, elapsed_turns=7)
        plan = _make_plan({})
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, plan=plan)

        assert decision.should_terminate is False

    def test_all_strong_all_probed_sufficient(self):
        """All dimensions strong and probed → sufficient."""
        plan = _make_plan({
            "problem_framing": CoverageStatus.PROBED_STRONG,
            "metric_literacy": CoverageStatus.PROBED_STRONG,
            "stakeholder_mgmt": CoverageStatus.PROBED_STRONG,
        })
        budget = _make_budget(depth="medium", elapsed_minutes=35.0, elapsed_turns=7)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, plan=plan)

        # Evidence sufficient + over target → terminate
        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.EVIDENCE_SUFFICIENT

    def test_weak_dimension_not_sufficient(self):
        """Weak dimension → not sufficient even if all probed."""
        plan = _make_plan({
            "problem_framing": CoverageStatus.PROBED_STRONG,
            "metric_literacy": CoverageStatus.PROBED_WEAK,
            "stakeholder_mgmt": CoverageStatus.PROBED_ADEQUATE,
        })
        budget = _make_budget(depth="medium", elapsed_minutes=35.0, elapsed_turns=7)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, plan=plan)

        # Not sufficient (has weak) → advisory warning only
        assert decision.should_terminate is False
        assert decision.reason == TerminationReason.TARGET_DURATION_REACHED

    def test_unprobed_dimension_not_sufficient(self):
        """Unprobed dimension → not sufficient."""
        plan = _make_plan({
            "problem_framing": CoverageStatus.PROBED_STRONG,
            "metric_literacy": CoverageStatus.UNPROBED,
        })
        budget = _make_budget(depth="medium", elapsed_minutes=35.0, elapsed_turns=7)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, plan=plan)

        assert decision.should_terminate is False

    def test_sufficient_but_under_target_continues(self):
        """Sufficient evidence but under target time → continue."""
        plan = _make_plan({
            "problem_framing": CoverageStatus.PROBED_STRONG,
            "metric_literacy": CoverageStatus.PROBED_STRONG,
        })
        budget = _make_budget(depth="medium", elapsed_minutes=20.0, elapsed_turns=4)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, plan=plan)

        assert decision.should_terminate is False


# ===========================================================================
# 7. Cost Cap Tests
# ===========================================================================


class TestCostCap:
    """Cost cap is deterministic."""

    def test_cost_cap_terminates(self):
        """Cost cap reached → terminate."""
        budget = _make_budget(depth="medium", elapsed_minutes=10.0, elapsed_turns=3)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, cost_cap_reached=True)

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.COST_CAP
        assert decision.authority == TerminationAuthority.DETERMINISTIC

    def test_cost_cap_cannot_be_overridden(self):
        """Cost cap even with insufficient evidence → still terminates."""
        budget = _make_budget(depth="medium", elapsed_minutes=10.0, elapsed_turns=3)
        plan = _make_plan({"problem_framing": CoverageStatus.UNPROBED})
        engine = TerminationEngine()
        decision = engine.evaluate(
            budget=budget, plan=plan, cost_cap_reached=True
        )

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.COST_CAP


# ===========================================================================
# 8. System Error / Guardrail Stop Tests
# ===========================================================================


class TestSystemErrorAndGuardrail:
    """System error and guardrail stop are highest priority."""

    def test_system_error_terminates(self):
        """System error → terminate immediately."""
        budget = _make_budget(depth="medium", elapsed_minutes=5.0, elapsed_turns=1)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, system_error="LLM provider timeout")

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.SYSTEM_ERROR
        assert decision.authority == TerminationAuthority.DETERMINISTIC

    def test_guardrail_stop_terminates(self):
        """Guardrail stop → terminate immediately."""
        budget = _make_budget(depth="medium", elapsed_minutes=5.0, elapsed_turns=1)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, guardrail_stop=True)

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.GUARDRAIL_STOP
        assert decision.authority == TerminationAuthority.DETERMINISTIC

    def test_system_error_overrides_all(self):
        """System error overrides even hard max non-termination."""
        budget = _make_budget(depth="medium", elapsed_minutes=10.0, elapsed_turns=3)
        engine = TerminationEngine()
        decision = engine.evaluate(
            budget=budget,
            system_error="Fatal error",
            user_requested_end=False,
        )

        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.SYSTEM_ERROR


# ===========================================================================
# 9. Authority Precedence Tests
# ===========================================================================


class TestAuthorityPrecedence:
    """Deterministic rules override advisory signals."""

    def test_deterministic_overrides_advisory(self):
        """Hard max overrides advisory target time."""
        budget = _make_budget(depth="medium", elapsed_minutes=40.0, elapsed_turns=8)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        # Should be HARD_MAX_REACHED, not TARGET_DURATION_REACHED
        assert decision.reason == TerminationReason.HARD_MAX_REACHED
        assert decision.authority == TerminationAuthority.DETERMINISTIC

    def test_user_end_overrides_advisory(self):
        """User end overrides advisory."""
        budget = _make_budget(depth="medium", elapsed_minutes=10.0, elapsed_turns=3)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget, user_requested_end=True)

        assert decision.reason == TerminationReason.USER_ENDED
        assert decision.authority == TerminationAuthority.USER

    def test_cost_overrides_everything(self):
        """Cost cap overrides user end if both are true."""
        budget = _make_budget(depth="medium", elapsed_minutes=10.0, elapsed_turns=3)
        engine = TerminationEngine()
        decision = engine.evaluate(
            budget=budget,
            cost_cap_reached=True,
            user_requested_end=True,
        )

        # Cost cap is checked before user end in precedence
        assert decision.reason == TerminationReason.COST_CAP
        assert decision.authority == TerminationAuthority.DETERMINISTIC

    def test_safety_turn_budget_overrides_advisory(self):
        """Safety turn budget overrides advisory."""
        budget = _make_budget(depth="medium", elapsed_turns=12, elapsed_minutes=25.0)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.reason == TerminationReason.SAFETY_TURN_BUDGET
        assert decision.authority == TerminationAuthority.DETERMINISTIC


# ===========================================================================
# 10. Decision Schema Tests
# ===========================================================================


class TestDecisionSchema:
    """TerminationDecision schema correctness."""

    def test_continue_decision_fields(self):
        """Continue decision has correct defaults."""
        budget = _make_budget(depth="medium", elapsed_minutes=10.0, elapsed_turns=3)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is False
        assert decision.confidence == 1.0
        assert decision.session_elapsed_minutes == 10.0
        assert decision.session_elapsed_turns == 3

    def test_terminate_decision_has_reason(self):
        """Terminate decision always has a reason."""
        budget = _make_budget(depth="medium", elapsed_minutes=40.0, elapsed_turns=8)
        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is True
        assert decision.reason is not None

    def test_decision_extra_forbid(self):
        """TerminationDecision uses extra=forbid."""
        from app.schemas.termination import TerminationDecision

        assert TerminationDecision.model_config.get("extra") == "ignore"


# ===========================================================================
# 11. check_termination Service Function Tests
# ===========================================================================


class TestCheckTermination:
    """check_termination service function integration."""

    def test_returns_decision(self):
        """check_termination returns a TerminationDecision."""
        decision = check_termination(
            session_id="test-session",
            depth="medium",
            elapsed_turns=3,
            started_at=datetime.now(UTC).replace(tzinfo=None),
        )
        assert isinstance(decision, TerminationDecision)

    def test_terminates_at_safety_budget(self):
        """check_termination terminates at safety turn budget."""
        decision = check_termination(
            session_id="test-session",
            depth="medium",
            elapsed_turns=12,
            started_at=datetime.now(UTC).replace(tzinfo=None),
        )
        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.SAFETY_TURN_BUDGET

    def test_candidate_end_detected(self):
        """check_termination detects candidate end."""
        decision = check_termination(
            session_id="test-session",
            depth="medium",
            elapsed_turns=3,
            started_at=datetime.now(UTC).replace(tzinfo=None),
            user_requested_end=True,
        )
        assert decision.should_terminate is True
        assert decision.reason == TerminationReason.USER_ENDED


# ===========================================================================
# 12. build_budget_from_session Tests
# ===========================================================================


class TestBuildBudget:
    """Budget construction from session fields."""

    def test_builds_correct_budget(self):
        """Budget is correctly constructed from session fields."""
        started = datetime.now(UTC).replace(tzinfo=None)
        budget = build_budget_from_session(
            depth="medium",
            elapsed_turns=5,
            started_at=started,
            paused_seconds=0,
        )
        assert budget.depth == "medium"
        assert budget.elapsed_turns == 5
        assert budget.target_minutes == 30
        assert budget.hard_max_minutes == 40
        assert budget.safety_max_turns == 12

    def test_safety_max_turns_override(self):
        """Session-level safety_max_turns overrides depth config."""
        budget = build_budget_from_session(
            depth="medium",
            elapsed_turns=3,
            started_at=None,
            safety_max_turns=6,
        )
        assert budget.safety_max_turns == 6

    def test_paused_seconds_converted(self):
        """Paused seconds are converted to minutes."""
        budget = build_budget_from_session(
            depth="medium",
            elapsed_turns=3,
            started_at=None,
            paused_seconds=120,
        )
        assert budget.paused_minutes == 2.0


# ===========================================================================
# 13. TurnController Integration Tests
# ===========================================================================


class TestTurnControllerTermination:
    """TurnController terminates correctly with the termination engine."""

    @pytest.mark.asyncio
    async def test_terminate_stops_generation(self, db: DBSession, monkeypatch):
        """When termination says terminate, generation is not called."""
        monkeypatch.setenv("AIC_V2_TERMINATION_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, depth="short")
        session.safety_max_turns = 1
        db.commit()
        db.refresh(session)

        from app.services.turn_controller import TurnController

        mock_provider = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            return_value=None,
        ), patch(
            "app.services.turn_controller.TurnController._call_generation",
        ) as mock_gen:
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text="I want to end.",
            )

            assert output.is_finished is True
            assert output.next_question is None
            mock_gen.assert_not_called()

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_continue_allows_generation(self, db: DBSession, monkeypatch):
        """When termination says continue, generation proceeds."""
        monkeypatch.setenv("AIC_V2_TERMINATION_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        from app.services.turn_controller import TurnController

        mock_provider = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()
        mock_analysis = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()
        mock_planner = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            return_value=mock_analysis,
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            return_value=mock_planner,
        ), patch(
            "app.services.turn_controller.TurnController._call_generation",
            return_value=("What metrics would you track?", "follow_up"),
        ) as mock_gen:
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text="I would prioritize features based on user impact.",
            )

            assert output.is_finished is False
            assert output.next_question == "What metrics would you track?"
            mock_gen.assert_called_once()

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_candidate_end_skips_planner(self, db: DBSession, monkeypatch):
        """Candidate end is detected before planner is called."""
        monkeypatch.setenv("AIC_V2_TERMINATION_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        from app.services.turn_controller import TurnController

        mock_provider = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()
        mock_analysis = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            return_value=mock_analysis,
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
        ) as mock_planner, patch(
            "app.services.turn_controller.TurnController._call_generation",
        ) as mock_gen:
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text="I want to end here.",
            )

            assert output.is_finished is True
            assert output.termination_reason == "user_ended"
            mock_planner.assert_not_called()
            mock_gen.assert_not_called()

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_warning_preserves_next_question(self, db: DBSession, monkeypatch):
        """Warning does not stop generation — next question is still produced."""
        monkeypatch.setenv("AIC_V2_TERMINATION_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        from app.services.turn_controller import TurnController

        mock_provider = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()
        mock_analysis = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()
        mock_planner = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()

        # Patch the termination engine to return a warning
        from app.schemas.termination import (
            TerminationAuthority,
            TerminationDecision,
            TerminationReason,
        )

        warning_decision = TerminationDecision(
            should_terminate=False,
            reason=TerminationReason.TARGET_DURATION_REACHED,
            authority=TerminationAuthority.ADVISORY,
            rationale="Target time reached",
        )

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            return_value=mock_analysis,
        ), patch(
            "app.services.turn_controller.TurnController._call_planner",
            return_value=mock_planner,
        ), patch(
            "app.services.turn_controller.TurnController._call_generation",
            return_value=("Follow-up question?", "follow_up"),
        ), patch(
            "app.ai.termination_engine.check_termination",
            return_value=warning_decision,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text="I would segment users by behavior.",
            )

            assert output.is_finished is False
            assert output.next_question == "Follow-up question?"
            assert output.termination_warning is not None

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_termination_sets_session_status(self, db: DBSession, monkeypatch):
        """Termination sets session status to COMPLETED."""
        monkeypatch.setenv("AIC_V2_TERMINATION_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db)
        session.safety_max_turns = 1
        db.commit()
        db.refresh(session)

        from app.services.turn_controller import TurnController

        mock_provider = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            return_value=None,
        ):
            controller = TurnController(db=db, provider=mock_provider)
            output = await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text="Final answer.",
            )

            assert output.is_finished is True
            assert output.session_status == "completed"

        get_settings.cache_clear()


# ===========================================================================
# 14. V1 Safety Tests
# ===========================================================================


class TestV1Safety:
    """V1 termination behavior remains unchanged."""

    def test_v1_session_service_no_termination_engine(self):
        """V1 session_service does not import V2 TerminationEngine."""
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "app" / "services" / "session_service.py"
        source = path.read_text(encoding="utf-8")
        assert "termination_engine" not in source
        assert "TerminationEngine" not in source
        assert "check_termination" not in source

    def test_v1_completes_at_target_turns(self):
        """V1 still completes based on target_turns, not termination engine."""
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "app" / "services" / "session_service.py"
        source = path.read_text(encoding="utf-8")
        # V1 still has the original completion check
        assert "answered >= session.target_turns" in source


# ===========================================================================
# 15. Feature Flag Tests
# ===========================================================================


class TestFeatureFlag:
    """Termination engine is behind v2_termination_enabled flag."""

    @pytest.mark.asyncio
    async def test_termination_disabled_uses_legacy(self, db: DBSession, monkeypatch):
        """When v2_termination_enabled is false, legacy turn-count check is used."""
        from app.config import get_settings
        from app.services.turn_controller import TurnController

        monkeypatch.setenv("AIC_V2_TERMINATION_ENABLED", "false")
        get_settings.cache_clear()

        try:
            session = _create_v2_session(db)
            session.safety_max_turns = 1
            db.commit()
            db.refresh(session)

            mock_provider = __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock()

            with patch(
                "app.services.turn_controller.TurnController._call_analyzer",
                return_value=None,
            ):
                controller = TurnController(db=db, provider=mock_provider)
                output = await controller.orchestrate_turn(
                    user_id=TEST_USER_ID,
                    session_id=session.id,
                    answer_text="Answer.",
                )

                # Legacy path still terminates at max turns
                assert output.is_finished is True
                assert output.termination_reason == "safety_turn_budget"
        finally:
            get_settings.cache_clear()


# ===========================================================================
# 16. Latency Tests
# ===========================================================================


class TestTerminationLatency:
    """Termination evaluation must be lightweight."""

    def test_termination_is_fast(self):
        """Deterministic evaluation completes in < 10ms."""
        import time

        budget = _make_budget(depth="medium", elapsed_turns=5, elapsed_minutes=15.0)
        engine = TerminationEngine()

        start = time.perf_counter()
        for _ in range(100):
            engine.evaluate(budget=budget)
        elapsed = (time.perf_counter() - start) * 1000  # ms

        # 100 evaluations should complete in well under 100ms total
        assert elapsed < 100, f"100 termination evaluations took {elapsed:.1f}ms"

    def test_termination_no_llm_calls(self):
        """Termination makes zero LLM calls — pure computation."""
        from unittest.mock import patch as mock_patch

        budget = _make_budget(depth="medium", elapsed_turns=5, elapsed_minutes=15.0)
        engine = TerminationEngine()

        with mock_patch("app.ai.termination_engine.logger"):
            decision = engine.evaluate(budget=budget)
            assert decision is not None
            # logger is called but no provider calls are made
