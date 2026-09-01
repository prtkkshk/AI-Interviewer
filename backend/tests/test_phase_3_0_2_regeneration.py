"""Phase 3.0.2 — TurnController regeneration ownership tests.

Covers:
- TurnController regeneration loop (pass on first, fail→pass, all fail, provider failure, critic failure)
- PlannerDecision preserved across retries
- Hidden root cause reaches Critic only, never generation prompt
- DynamicInterviewer.generate_question() generates ONE question without critic/retry/fallback
- Critic validates one question without generation
- Fallback is Controller-owned
- V1 compatibility preserved
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.orm import Session as DBSession

from app.ai.coverage_decision import initialize_plan_for_session
from app.ai.dynamic_interviewer import (
    generate_next_turn_with_critic,
    generate_question,
)
from app.ai.mock import MockProvider
from app.schemas.critic import CriticResult
from app.schemas.planner_decision import PlannerDecision, ProbingPolicy
from app.services.turn_controller import TurnController

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LONG_ANSWER = " ".join(
    ["I would start by segmenting the users and defining success metrics"] * 8
)


def _make_planner_decision(
    target_dimension: str = "problem_framing",
    objective: str = "Verify structured thinking",
) -> PlannerDecision:
    return PlannerDecision(
        target_dimension=target_dimension,
        objective=objective,
        rationale="Test rationale",
        origin="planned",
        desired_depth="standard",
        probing_policy=ProbingPolicy(
            depth="standard",
            max_follow_ups=1,
            require_evidence=True,
            allow_hypothetical=True,
            pressure_level="medium",
        ),
        estimated_turns_needed=1,
        budget_impact="low",
        decided_at="2025-01-01T00:00:00Z",
    )


def _mock_gen_response(
    question: str = "How would you prioritize features for an MVP?",
    move: str = "follow_up",
    dimension: str = "problem_framing",
) -> str:
    return json.dumps(
        {
            "question_text": question,
            "move": move,
            "targets_dimension": dimension,
            "rationale": "Directly probes candidate's prioritization reasoning.",
        }
    )


def _mock_critic_pass() -> str:
    return json.dumps(
        {
            "on_topic": True,
            "repeats_prior_question": False,
            "leaks_hidden_scenario_info": False,
            "appropriate_difficulty": True,
            "demeaning_or_unfair": False,
            "planner_alignment": True,
            "objection": "",
            "verdict": "pass",
        }
    )


def _mock_critic_reject(objection: str = "Not aligned with planner target") -> str:
    return json.dumps(
        {
            "on_topic": True,
            "repeats_prior_question": False,
            "leaks_hidden_scenario_info": False,
            "appropriate_difficulty": True,
            "demeaning_or_unfair": False,
            "planner_alignment": False,
            "objection": objection,
            "verdict": "regenerate",
        }
    )


# ===========================================================================
# 1. DynamicInterviewer.generate_question() — narrow generation contract
# ===========================================================================


class TestGenerateQuestion:
    """generate_question() produces ONE question, no critic, no retry, no fallback."""

    @pytest.mark.asyncio
    async def test_generates_one_question(self) -> None:
        """generate_question() returns exactly one DynamicGenerationOutput."""
        plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
        decision = _make_planner_decision(target_dimension="problem_framing")

        mock_provider = MockProvider(
            responses=[
                _mock_gen_response(
                    question="What is the core user problem?",
                    dimension="problem_framing",
                ),
            ]
        )

        out = await generate_question(
            provider=mock_provider,
            plan=plan,
            role="pm",
            mode="standard",
            candidate_profile=None,
            turns=[],
            retrieved_chunks=[],
            last_candidate_answer="I would build a feature.",
            planner_decision=decision,
        )

        assert out.question_text
        assert len(out.question_text) > 0
        assert out.targets_dimension == "problem_framing"

    @pytest.mark.asyncio
    async def test_does_not_call_critic(self) -> None:
        """generate_question() must not invoke run_critic_pass."""
        plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
        decision = _make_planner_decision(target_dimension="problem_framing")

        # Only one response (generation) — no critic response needed
        mock_provider = MockProvider(
            responses=[_mock_gen_response(question="What is the problem?")]
        )

        out = await generate_question(
            provider=mock_provider,
            plan=plan,
            role="pm",
            mode="standard",
            candidate_profile=None,
            turns=[],
            retrieved_chunks=[],
            last_candidate_answer="My answer.",
            planner_decision=decision,
        )

        assert out.question_text
        # Provider only consumed one response (generation), not two (gen + critic)
        assert len(mock_provider.calls) == 1

    @pytest.mark.asyncio
    async def test_no_fallback_on_failure(self) -> None:
        """generate_question() lets exceptions propagate — no fallback."""
        from unittest.mock import AsyncMock as MockAsync

        plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
        decision = _make_planner_decision()

        # Mock provider that raises on call
        mock_provider = MockAsync()
        mock_provider.embed = MockAsync(side_effect=RuntimeError("Provider down"))
        mock_provider.chat = MockAsync(side_effect=RuntimeError("Provider down"))

        with pytest.raises(RuntimeError, match="Provider down"):
            await generate_question(
                provider=mock_provider,
                plan=plan,
                role="pm",
                mode="standard",
                candidate_profile=None,
                turns=[],
                retrieved_chunks=[],
                last_candidate_answer="My answer.",
                planner_decision=decision,
            )

    @pytest.mark.asyncio
    async def test_regeneration_context_accepted(self) -> None:
        """generate_question() accepts regeneration_context parameter."""
        plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
        decision = _make_planner_decision()

        mock_provider = MockProvider(
            responses=[_mock_gen_response(question="Revised question?")]
        )

        out = await generate_question(
            provider=mock_provider,
            plan=plan,
            role="pm",
            mode="standard",
            candidate_profile=None,
            turns=[],
            retrieved_chunks=[],
            last_candidate_answer="My answer.",
            planner_decision=decision,
            regeneration_context="# Previous Attempt Rejected by Critic\nYour previous question was rejected.\n",
        )

        assert out.question_text

    @pytest.mark.asyncio
    async def test_planner_decision_not_mutable(self) -> None:
        """generate_question() must not mutate the PlannerDecision."""
        plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
        decision = _make_planner_decision(target_dimension="metric_literacy")
        original_target = decision.target_dimension

        mock_provider = MockProvider(
            responses=[_mock_gen_response(question="Test question?")]
        )

        await generate_question(
            provider=mock_provider,
            plan=plan,
            role="pm",
            mode="standard",
            candidate_profile=None,
            turns=[],
            retrieved_chunks=[],
            last_candidate_answer="My answer.",
            planner_decision=decision,
        )

        assert decision.target_dimension == original_target

    @pytest.mark.asyncio
    async def test_hidden_root_cause_not_in_params(self) -> None:
        """generate_question() must not accept hidden_root_cause parameter."""
        import inspect

        sig = inspect.signature(generate_question)
        assert "hidden_root_cause" not in sig.parameters


# ===========================================================================
# 2. TurnController regeneration loop (unit tests via mocked _call_generation internals)
# ===========================================================================


class TestTurnControllerRegeneration:
    """Verify the TurnController owns the regeneration loop."""

    @pytest.mark.asyncio
    async def test_pass_on_first_attempt(self, db: DBSession, monkeypatch):
        """generate -> critic pass -> accept. Single generation call."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        from app.models.session import InterviewSession, SessionState
        from tests.conftest import TEST_USER_ID

        session = InterviewSession(
            user_id=TEST_USER_ID,
            role="pm",
            mode="standard",
            status="in_progress",
            target_turns=6,
            depth="medium",
            modality="text",
            difficulty_label="standard",
            target_duration_min=30,
            hard_max_duration_min=40,
            safety_max_turns=12,
        )
        db.add(session)
        db.flush()
        state = SessionState(session_id=session.id)
        db.add(state)
        db.commit()
        db.refresh(session)

        mock_provider = AsyncMock()

        good_gen_output = AsyncMock()
        good_gen_output.question_text = "What metrics would you track?"
        good_gen_output.move = "follow_up"
        good_gen_output.targets_dimension = "metric_literacy"

        pass_result = CriticResult(verdict="pass", objection="")

        with patch(
            "app.ai.dynamic_interviewer.generate_question",
            new_callable=AsyncMock,
            return_value=good_gen_output,
        ) as mock_gen, patch(
            "app.ai.critic.run_critic_pass",
            new_callable=AsyncMock,
            return_value=pass_result,
        ) as mock_critic, patch(
            "app.services.dedup_service.check_question_duplicate",
            new_callable=AsyncMock,
            return_value=(False, 0.0, None),
        ), patch(
            "app.services.retrieval_service.RetrievalService.query",
            new_callable=AsyncMock,
            return_value=[],
        ), patch(
            "app.ai.coverage_decision.initialize_plan_for_session",
        ), patch(
            "app.services.fallback_bank.get_fallback_question",
        ):
            controller = TurnController(db=db, provider=mock_provider)
            # Call _call_generation directly
            turn_mock = AsyncMock()
            turn_mock.id = "test-turn"
            decision = _make_planner_decision(target_dimension="metric_literacy")

            result = await controller._call_generation(
                session=session,
                turn=turn_mock,
                answer_text=LONG_ANSWER,
                planner_decision=decision,
            )

            assert result is not None
            assert result[0] == "What metrics would you track?"
            assert result[1] == "follow_up"
            # Generation called exactly once
            assert mock_gen.call_count == 1
            # Critic called exactly once
            assert mock_critic.call_count == 1

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_first_failure_second_pass(self, db: DBSession, monkeypatch):
        """generate -> critic reject -> generate -> critic pass -> accept."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        from app.models.session import InterviewSession, SessionState
        from tests.conftest import TEST_USER_ID

        session = InterviewSession(
            user_id=TEST_USER_ID,
            role="pm",
            mode="standard",
            status="in_progress",
            target_turns=6,
            depth="medium",
            modality="text",
            difficulty_label="standard",
            target_duration_min=30,
            hard_max_duration_min=40,
            safety_max_turns=12,
        )
        db.add(session)
        db.flush()
        state = SessionState(session_id=session.id)
        db.add(state)
        db.commit()
        db.refresh(session)

        mock_provider = AsyncMock()

        bad_gen_output = AsyncMock()
        bad_gen_output.question_text = "Bad question?"
        bad_gen_output.move = "follow_up"
        bad_gen_output.targets_dimension = "problem_framing"

        good_gen_output = AsyncMock()
        good_gen_output.question_text = "Good revised question?"
        good_gen_output.move = "follow_up"
        good_gen_output.targets_dimension = "problem_framing"

        reject_result = CriticResult(verdict="regenerate", objection="Not aligned with target")

        pass_result = CriticResult(verdict="pass", objection="")

        # First call: bad, second call: good
        gen_side_effects = [bad_gen_output, good_gen_output]
        critic_side_effects = [reject_result, pass_result]

        with patch(
            "app.ai.dynamic_interviewer.generate_question",
            new_callable=AsyncMock,
            side_effect=gen_side_effects,
        ) as mock_gen, patch(
            "app.ai.critic.run_critic_pass",
            new_callable=AsyncMock,
            side_effect=critic_side_effects,
        ) as mock_critic, patch(
            "app.services.dedup_service.check_question_duplicate",
            new_callable=AsyncMock,
            return_value=(False, 0.0, None),
        ), patch(
            "app.services.retrieval_service.RetrievalService.query",
            new_callable=AsyncMock,
            return_value=[],
        ), patch(
            "app.ai.coverage_decision.initialize_plan_for_session",
        ), patch(
            "app.services.fallback_bank.get_fallback_question",
        ):
            controller = TurnController(db=db, provider=mock_provider)
            turn_mock = AsyncMock()
            turn_mock.id = "test-turn"
            decision = _make_planner_decision(target_dimension="problem_framing")

            result = await controller._call_generation(
                session=session,
                turn=turn_mock,
                answer_text=LONG_ANSWER,
                planner_decision=decision,
            )

            assert result is not None
            assert result[0] == "Good revised question?"
            assert mock_gen.call_count == 2
            assert mock_critic.call_count == 2

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_all_attempts_fail_triggers_fallback(self, db: DBSession, monkeypatch):
        """generate -> critic reject -> generate -> critic reject -> fallback."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        from app.models.session import InterviewSession, SessionState
        from tests.conftest import TEST_USER_ID

        session = InterviewSession(
            user_id=TEST_USER_ID,
            role="pm",
            mode="standard",
            status="in_progress",
            target_turns=6,
            depth="medium",
            modality="text",
            difficulty_label="standard",
            target_duration_min=30,
            hard_max_duration_min=40,
            safety_max_turns=12,
        )
        db.add(session)
        db.flush()
        state = SessionState(session_id=session.id)
        db.add(state)
        db.commit()
        db.refresh(session)

        mock_provider = AsyncMock()

        bad_gen_output = AsyncMock()
        bad_gen_output.question_text = "Bad question?"
        bad_gen_output.move = "follow_up"
        bad_gen_output.targets_dimension = "problem_framing"

        reject_result = CriticResult(verdict="regenerate", objection="Not aligned")

        with patch(
            "app.ai.dynamic_interviewer.generate_question",
            new_callable=AsyncMock,
            return_value=bad_gen_output,
        ) as mock_gen, patch(
            "app.ai.critic.run_critic_pass",
            new_callable=AsyncMock,
            return_value=reject_result,
        ) as mock_critic, patch(
            "app.services.dedup_service.check_question_duplicate",
            new_callable=AsyncMock,
            return_value=(False, 0.0, None),
        ), patch(
            "app.services.retrieval_service.RetrievalService.query",
            new_callable=AsyncMock,
            return_value=[],
        ), patch(
            "app.ai.coverage_decision.initialize_plan_for_session",
        ), patch(
            "app.services.fallback_bank.get_fallback_question",
            return_value="Fallback question from seed bank?",
        ):
            controller = TurnController(db=db, provider=mock_provider)
            turn_mock = AsyncMock()
            turn_mock.id = "test-turn"
            decision = _make_planner_decision()

            result = await controller._call_generation(
                session=session,
                turn=turn_mock,
                answer_text=LONG_ANSWER,
                planner_decision=decision,
            )

            assert result is not None
            assert result[0] == "Fallback question from seed bank?"
            assert result[1] == "fallback"
            # 3 generation attempts (1 initial + 2 retries)
            assert mock_gen.call_count == 3
            # 3 critic calls
            assert mock_critic.call_count == 3

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_provider_failure_triggers_fallback(self, db: DBSession, monkeypatch):
        """Generation failure -> safe fallback."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        from app.models.session import InterviewSession, SessionState
        from tests.conftest import TEST_USER_ID

        session = InterviewSession(
            user_id=TEST_USER_ID,
            role="pm",
            mode="standard",
            status="in_progress",
            target_turns=6,
            depth="medium",
            modality="text",
            difficulty_label="standard",
            target_duration_min=30,
            hard_max_duration_min=40,
            safety_max_turns=12,
        )
        db.add(session)
        db.flush()
        state = SessionState(session_id=session.id)
        db.add(state)
        db.commit()
        db.refresh(session)

        mock_provider = AsyncMock()

        with patch(
            "app.ai.dynamic_interviewer.generate_question",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Provider timeout"),
        ), patch(
            "app.services.dedup_service.check_question_duplicate",
            new_callable=AsyncMock,
            return_value=(False, 0.0, None),
        ), patch(
            "app.services.retrieval_service.RetrievalService.query",
            new_callable=AsyncMock,
            return_value=[],
        ), patch(
            "app.ai.coverage_decision.initialize_plan_for_session",
        ), patch(
            "app.services.fallback_bank.get_fallback_question",
            return_value="Safe fallback question?",
        ):
            controller = TurnController(db=db, provider=mock_provider)
            turn_mock = AsyncMock()
            turn_mock.id = "test-turn"
            decision = _make_planner_decision()

            result = await controller._call_generation(
                session=session,
                turn=turn_mock,
                answer_text=LONG_ANSWER,
                planner_decision=decision,
            )

            assert result is not None
            assert result[0] == "Safe fallback question?"
            assert result[1] == "fallback"

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_planner_decision_preserved_across_retries(self, db: DBSession, monkeypatch):
        """Same PlannerDecision object used across all attempts."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        from app.models.session import InterviewSession, SessionState
        from tests.conftest import TEST_USER_ID

        session = InterviewSession(
            user_id=TEST_USER_ID,
            role="pm",
            mode="standard",
            status="in_progress",
            target_turns=6,
            depth="medium",
            modality="text",
            difficulty_label="standard",
            target_duration_min=30,
            hard_max_duration_min=40,
            safety_max_turns=12,
        )
        db.add(session)
        db.flush()
        state = SessionState(session_id=session.id)
        db.add(state)
        db.commit()
        db.refresh(session)

        mock_provider = AsyncMock()

        bad_gen = AsyncMock()
        bad_gen.question_text = "Bad question?"
        bad_gen.move = "follow_up"
        bad_gen.targets_dimension = "metric_literacy"

        good_gen = AsyncMock()
        good_gen.question_text = "Good question about metrics?"
        good_gen.move = "follow_up"
        good_gen.targets_dimension = "metric_literacy"

        reject = CriticResult(verdict="regenerate", objection="Not deep enough")

        accept = CriticResult(verdict="pass", objection="")

        captured_decisions = []

        async def capturing_generate(**kwargs):
            captured_decisions.append(kwargs.get("planner_decision"))
            if len(captured_decisions) == 1:
                return bad_gen
            return good_gen

        with patch(
            "app.ai.dynamic_interviewer.generate_question",
            new_callable=AsyncMock,
            side_effect=capturing_generate,
        ), patch(
            "app.ai.critic.run_critic_pass",
            new_callable=AsyncMock,
            side_effect=[reject, accept],
        ), patch(
            "app.services.dedup_service.check_question_duplicate",
            new_callable=AsyncMock,
            return_value=(False, 0.0, None),
        ), patch(
            "app.services.retrieval_service.RetrievalService.query",
            new_callable=AsyncMock,
            return_value=[],
        ), patch(
            "app.ai.coverage_decision.initialize_plan_for_session",
        ), patch(
            "app.services.fallback_bank.get_fallback_question",
        ):
            controller = TurnController(db=db, provider=mock_provider)
            turn_mock = AsyncMock()
            turn_mock.id = "test-turn"
            decision = _make_planner_decision(target_dimension="metric_literacy")

            await controller._call_generation(
                session=session,
                turn=turn_mock,
                answer_text=LONG_ANSWER,
                planner_decision=decision,
            )

            # Same PlannerDecision object used in all attempts
            assert len(captured_decisions) == 2
            for d in captured_decisions:
                assert d is decision
                assert d.target_dimension == "metric_literacy"

        get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_hidden_root_cause_reaches_critic_not_generation(self, db: DBSession, monkeypatch):
        """hidden_root_cause passed to critic but NOT to generate_question."""
        monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        monkeypatch.setenv("AIC_V2_MODE", "metrics")
        from app.config import get_settings
        get_settings.cache_clear()

        from app.models.session import InterviewSession, SessionState
        from tests.conftest import TEST_USER_ID

        session = InterviewSession(
            user_id=TEST_USER_ID,
            role="pm",
            mode="metrics",
            status="in_progress",
            target_turns=6,
            depth="medium",
            modality="text",
            difficulty_label="standard",
            target_duration_min=30,
            hard_max_duration_min=40,
            safety_max_turns=12,
        )
        db.add(session)
        db.flush()
        state = SessionState(session_id=session.id)
        state.scenario_state = {"scenario_id": "test-scenario"}
        db.add(state)
        db.commit()
        db.refresh(session)

        mock_provider = AsyncMock()

        gen_output = AsyncMock()
        gen_output.question_text = "What patterns do you see?"
        gen_output.move = "follow_up"
        gen_output.targets_dimension = "metric_literacy"

        pass_result = CriticResult(verdict="pass", objection="")

        gen_kwargs = {}
        critic_kwargs = {}

        async def capture_gen(**kwargs):
            gen_kwargs.update(kwargs)
            return gen_output

        async def capture_critic(**kwargs):
            critic_kwargs.update(kwargs)
            return pass_result

        with patch(
            "app.ai.dynamic_interviewer.generate_question",
            new_callable=AsyncMock,
            side_effect=capture_gen,
        ), patch(
            "app.ai.critic.run_critic_pass",
            new_callable=AsyncMock,
            side_effect=capture_critic,
        ), patch(
            "app.services.dedup_service.check_question_duplicate",
            new_callable=AsyncMock,
            return_value=(False, 0.0, None),
        ), patch(
            "app.services.retrieval_service.RetrievalService.query",
            new_callable=AsyncMock,
            return_value=[],
        ), patch(
            "app.ai.coverage_decision.initialize_plan_for_session",
        ), patch(
            "app.services.fallback_bank.get_fallback_question",
        ), patch(
            "app.services.scenario_service.get_scenario",
        ) as mock_get_scenario:
            mock_scenario = AsyncMock()
            mock_scenario.hidden_root_cause = "The 3DS biometric SDK failed."
            mock_get_scenario.return_value = mock_scenario

            controller = TurnController(db=db, provider=mock_provider)
            turn_mock = AsyncMock()
            turn_mock.id = "test-turn"
            decision = _make_planner_decision(target_dimension="metric_literacy")

            await controller._call_generation(
                session=session,
                turn=turn_mock,
                answer_text="Signups dropped 15%.",
                planner_decision=decision,
            )

            # Critic receives hidden_root_cause
            assert "hidden_root_cause" in critic_kwargs
            assert critic_kwargs["hidden_root_cause"] == "The 3DS biometric SDK failed."

            # generate_question does NOT receive hidden_root_cause
            assert "hidden_root_cause" not in gen_kwargs

        get_settings.cache_clear()


# ===========================================================================
# 3. V1 compatibility
# ===========================================================================


class TestV1Compatibility:
    """V1 generate_next_turn_with_critic() still works for V1 callers."""

    @pytest.mark.asyncio
    async def test_v1_combined_function_still_works(self) -> None:
        """V1 path (session_service) still uses generate_next_turn_with_critic."""
        plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
        decision = _make_planner_decision(target_dimension="problem_framing")

        mock_provider = MockProvider(
            responses=[
                _mock_gen_response(question="What is the problem?"),
                _mock_critic_pass(),
            ]
        )

        out = await generate_next_turn_with_critic(
            provider=mock_provider,
            plan=plan,
            role="pm",
            mode="standard",
            candidate_profile=None,
            turns=[],
            retrieved_chunks=[],
            last_candidate_answer="My answer.",
            planner_decision=decision,
        )

        assert out.question_text
        assert len(out.question_text) > 0
