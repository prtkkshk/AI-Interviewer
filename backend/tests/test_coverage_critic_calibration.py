"""Deterministic regression tests for Phase 9.2.5B: Coverage Credit and Critic Calibration Fix.

Covers:
1. Multi-dimension crediting from one strong answer.
2. Normalized dimension persistence (handling raw names, spaces, hyphens, slashes, aliases).
3. Planner advancement after coverage updates (skipping probed strong, prioritizing unprobed specific over generic).
4. No unnecessary repeat of already-covered dimensions.
5. Level-1 difficulty calibration.
6. Duplicate prevention before Critic.
7. Benign standard-mode terminology not triggering hidden-state rejection.
8. Genuine Metrics hidden-root-cause leakage still rejected.
"""

from __future__ import annotations

import json

import pytest

from app.ai.coverage_decision import (
    apply_coverage_decision,
    initialize_plan_for_session,
    normalize_dimension_id,
    select_next_coverage_target,
)
from app.ai.critic import check_hidden_root_cause_leak, run_critic_pass
from app.ai.interview_planner import _prioritize_candidates
from app.ai.mock import MockProvider
from app.schemas.interview_plan import (
    CoverageClassificationItem,
    CoverageClassificationResult,
    CoverageStatus,
    QuestionFingerprint,
)
from app.schemas.turn_analysis import QualityCategory, TurnAnalysis
from app.services.dedup_service import check_question_duplicate


class TestMultiDimensionCoverageCredit:
    """Multi-dimension coverage credit and normalized persistence."""

    def test_multi_dimension_crediting_from_one_strong_answer(self) -> None:
        """A strong comprehensive answer credits multiple unprobed dimensions simultaneously."""
        plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
        initial_unprobed = sum(1 for c in plan.coverage.values() if c.status == CoverageStatus.UNPROBED)
        assert initial_unprobed == len(plan.coverage)

        classification = CoverageClassificationResult(
            targeted_dimensions=[
                CoverageClassificationItem(
                    dimension_id="problem_framing",
                    assessed_quality="strong",
                    evidence_snippet="The core problem is high drop-off during onboarding due to cognitive overload.",
                    reasoning="Clearly articulates root user problem before solutions.",
                ),
                CoverageClassificationItem(
                    dimension_id="user_understanding",
                    assessed_quality="strong",
                    evidence_snippet="First-time users vs power users have distinct mental models.",
                    reasoning="Segments users thoughtfully.",
                ),
                CoverageClassificationItem(
                    dimension_id="metric_literacy",
                    assessed_quality="strong",
                    evidence_snippet="I would track onboarding completion rate paired with Day-7 retention as counter-metric.",
                    reasoning="Pairs primary metric with counter-metric.",
                ),
                CoverageClassificationItem(
                    dimension_id="tradeoff_awareness",
                    assessed_quality="strong",
                    evidence_snippet="Shortening the flow reduces verification friction but increases fraudulent signups.",
                    reasoning="Explicitly evaluates conversion vs security tradeoff.",
                ),
                CoverageClassificationItem(
                    dimension_id="structure",
                    assessed_quality="strong",
                    evidence_snippet="First I'll frame the user, then define metrics, and lastly discuss tradeoffs.",
                    reasoning="Logically organized answer.",
                ),
            ],
            turn_quality="strong",
            summary_of_answer="Candidate structured problem framing, user segmentation, paired metrics, and key tradeoffs.",
        )

        updated_plan = apply_coverage_decision(plan, classification, turn_index=0)

        # All 5 dimensions must now be PROBED_STRONG
        credited_dims = ["problem_framing", "user_understanding", "metric_literacy", "tradeoff_awareness", "structure"]
        for dim in credited_dims:
            assert updated_plan.coverage[dim].status == CoverageStatus.PROBED_STRONG
            assert updated_plan.coverage[dim].turns == [0]
            assert updated_plan.coverage[dim].last_evidence_snippet is not None

        # Coverage rate increases by 5 dimensions
        probed_count = sum(1 for c in updated_plan.coverage.values() if c.status != CoverageStatus.UNPROBED)
        assert probed_count == 5
        assert updated_plan.total_turns_covered == 1
        assert updated_plan.consecutive_strong_turns == 1

    def test_normalized_dimension_persistence(self) -> None:
        """Raw dimension names, aliases, display names, and formatting variations resolve correctly."""
        plan = initialize_plan_for_session(role="ai_pm", mode="standard", target_turns=5)

        test_cases = [
            ("Problem Framing", "problem_framing"),
            ("ML/LLM Concept Fluency", "ml_concept_fluency"),
            ("ml_llm_concept_fluency", "ml_concept_fluency"),
            ("ml_fluency", "ml_concept_fluency"),
            ("Failure-Mode/Guardrail Awareness", "failure_mode_awareness"),
            ("failure_mode_guardrail_awareness", "failure_mode_awareness"),
            ("failure_modes", "failure_mode_awareness"),
            ("failure_mode", "failure_mode_awareness"),
            ("ai_feasibility", "ai_feasibility_awareness"),
            ("feasibility", "ai_feasibility_awareness"),
            ("AI Feasibility Awareness", "ai_feasibility_awareness"),
            ("metrics", "metric_literacy"),
            ("tradeoffs", "tradeoff_awareness"),
            ("user_empathy", "user_understanding"),
            ("prioritization", "prioritization_logic"),
            ("Evaluation Thinking", "evaluation_thinking"),
        ]

        for raw_name, expected_id in test_cases:
            resolved = normalize_dimension_id(raw_name, plan.coverage)
            assert resolved == expected_id, f"Failed to normalize {raw_name!r} to {expected_id!r}, got {resolved!r}"

        # Applying aliases via classification updates the canonical rubric dimensions
        classification = CoverageClassificationResult(
            targeted_dimensions=[
                CoverageClassificationItem(
                    dimension_id="ML/LLM Concept Fluency",
                    assessed_quality="strong",
                    evidence_snippet="RAG provides fresh context without expensive fine-tuning.",
                    reasoning="Accurate technical differentiation.",
                ),
                CoverageClassificationItem(
                    dimension_id="failure-mode/guardrail_awareness",
                    assessed_quality="adequate",
                    evidence_snippet="We need fallback prompts for high-temperature hallucinations.",
                    reasoning="Identified basic failure mode.",
                ),
                CoverageClassificationItem(
                    dimension_id="metrics",
                    assessed_quality="strong",
                    evidence_snippet="Track task success rate and latency P95.",
                    reasoning="Sensible operational metrics.",
                ),
            ],
            turn_quality="strong",
            summary_of_answer="Candidate demonstrated ML concepts, guardrails, and metrics.",
        )

        updated_plan = apply_coverage_decision(plan, classification, turn_index=1)
        assert updated_plan.coverage["ml_concept_fluency"].status == CoverageStatus.PROBED_STRONG
        assert updated_plan.coverage["failure_mode_awareness"].status == CoverageStatus.PROBED_ADEQUATE
        assert updated_plan.coverage["metric_literacy"].status == CoverageStatus.PROBED_STRONG


class TestPlannerAdvancementAndDeduplication:
    """Planner progression and duplicate prevention."""

    def test_planner_advancement_after_coverage_updates(self) -> None:
        """Planner advances to remaining unprobed dimensions, skipping probed_strong dimensions."""
        plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)

        # Mark 5 dimensions as probed strong
        classification = CoverageClassificationResult(
            targeted_dimensions=[
                CoverageClassificationItem(dimension_id="problem_framing", assessed_quality="strong"),
                CoverageClassificationItem(dimension_id="user_understanding", assessed_quality="strong"),
                CoverageClassificationItem(dimension_id="prioritization_logic", assessed_quality="strong"),
                CoverageClassificationItem(dimension_id="tradeoff_awareness", assessed_quality="strong"),
                CoverageClassificationItem(dimension_id="structure", assessed_quality="strong"),
            ],
            turn_quality="strong",
        )
        plan = apply_coverage_decision(plan, classification, turn_index=0)

        # Next target should be an unprobed specific dimension (e.g. metric_literacy)
        next_target = select_next_coverage_target(plan)
        assert next_target is not None
        assert next_target not in {"problem_framing", "user_understanding", "prioritization_logic", "tradeoff_awareness", "structure"}
        assert plan.coverage[next_target].status == CoverageStatus.UNPROBED

        # In InterviewPlanner candidates prioritization:
        analysis = TurnAnalysis(
            session_id="test-session",
            turn_index=0,
            coverage_classifications=[],
            overall_turn_quality=QualityCategory.STRONG,
            strength_signals=[],
            weakness_signals=[],
            uncertainty_signals=[],
            contradiction_flags=[],
            emergent_targets=[],
            mode_specific_signals={},
            difficulty_snapshot={},
            analyzer_model="test",
            analyzer_prompt_version=1,
            latency_ms=0,
            analyzed_at="2026-08-27T00:00:00Z",
        )

        candidates = _prioritize_candidates(
            analysis=analysis,
            plan=plan,
            blueprint_competencies=[],
            blueprint_priorities={},
            candidate_gaps=[],
            dedup_targets=[],
            all_dimensions=list(plan.coverage.keys()),
        )

        candidate_dim_ids = [c["dimension_id"] for c in candidates]
        # Probed strong dimensions must be excluded from candidates
        assert "problem_framing" not in candidate_dim_ids
        assert "user_understanding" not in candidate_dim_ids
        assert "prioritization_logic" not in candidate_dim_ids
        assert "tradeoff_awareness" not in candidate_dim_ids
        assert "structure" not in candidate_dim_ids

        # Unprobed specific dimensions should lead the ranking
        assert len(candidates) > 0
        top_dim = candidates[0]["dimension_id"]
        assert plan.coverage[top_dim].status == CoverageStatus.UNPROBED

    def test_no_unnecessary_repeat_of_already_covered_dimensions(self) -> None:
        """When all dimensions in a tier are probed_strong, select_next_coverage_target returns None or advances."""
        plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
        for dim in plan.coverage:
            plan.coverage[dim].status = CoverageStatus.PROBED_STRONG

        # With all dimensions probed strong, select_next_coverage_target returns None
        assert select_next_coverage_target(plan) is None

    @pytest.mark.asyncio
    async def test_duplicate_prevention_before_critic(self) -> None:
        """check_question_duplicate detects near-identical questions before Critic LLM evaluation."""
        provider = MockProvider()
        fingerprints = [
            QuestionFingerprint(turn_index=0, question_text="What success metrics would you track for this AI search feature?"),
            QuestionFingerprint(turn_index=1, question_text="How would you segment the primary user cohorts for this product?"),
        ]

        # Exact duplicate
        is_dup, score, matched = await check_question_duplicate(
            "What success metrics would you track for this AI search feature?",
            fingerprints,
            provider,
        )
        assert is_dup is True
        assert matched is not None
        assert matched.turn_index == 0


class TestCriticCalibrationAndSafety:
    """Critic difficulty calibration, leak protection, and fairness."""

    @pytest.mark.asyncio
    async def test_level_1_difficulty_calibration_passes_basic_questions(self) -> None:
        """A Level 1 question asking for foundational frameworks or intuitive metrics passes the critic."""
        plan = initialize_plan_for_session(role="ai_pm", mode="standard", target_turns=5)
        plan.difficulty_level = 1

        mock_critic_res = json.dumps({
            "on_topic": True,
            "repeats_prior_question": False,
            "leaks_hidden_scenario_info": False,
            "appropriate_difficulty": True,
            "demeaning_or_unfair": False,
            "planner_alignment": True,
            "probing_policy_alignment": True,
            "objection": "",
            "verdict": "pass",
        })
        provider = MockProvider(responses=[mock_critic_res])

        result = await run_critic_pass(
            provider=provider,
            proposed_question="What qualitative signals or simple metrics would you look at to evaluate whether search results are helpful?",
            plan=plan,
            role="ai_pm",
            mode="standard",
            asked_questions=["How would you frame the problem?"],
        )

        assert result.verdict == "pass"
        assert result.appropriate_difficulty is True

    @pytest.mark.asyncio
    async def test_benign_standard_mode_terminology_not_triggering_leak_rejection(self) -> None:
        """In standard mode (or when hidden_root_cause is None), standard technical terminology does not trigger leak."""
        plan = initialize_plan_for_session(role="ai_pm", mode="standard", target_turns=5)

        # Standard technical question mentioning distribution shifts and hallucinations
        proposed_q = "How would you monitor for prompt distribution shifts and code suggestion hallucinations after rollout?"

        mock_critic_res = json.dumps({
            "on_topic": True,
            "repeats_prior_question": False,
            "leaks_hidden_scenario_info": False,
            "appropriate_difficulty": True,
            "demeaning_or_unfair": False,
            "planner_alignment": True,
            "probing_policy_alignment": True,
            "objection": "",
            "verdict": "pass",
        })
        provider = MockProvider(responses=[mock_critic_res])

        result = await run_critic_pass(
            provider=provider,
            proposed_question=proposed_q,
            plan=plan,
            role="ai_pm",
            mode="standard",
            asked_questions=[],
            hidden_root_cause=None,
        )

        assert result.verdict == "pass"
        assert result.leaks_hidden_scenario_info is False

    @pytest.mark.asyncio
    async def test_genuine_metrics_hidden_root_cause_leakage_still_rejected(self) -> None:
        """In Metrics mode with a hidden root cause, genuine leakage is caught deterministically and rejected."""
        plan = initialize_plan_for_session(role="pm", mode="metrics", target_turns=5)
        hidden_root_cause = "A broken partner referral link caused signups to drop 91% on Tuesday."

        leaking_question = "Did you check whether the broken partner referral link caused the 91% drop?"

        # Deterministic check
        is_leaking, reason = check_hidden_root_cause_leak(leaking_question, hidden_root_cause)
        assert is_leaking is True
        assert len(reason) > 0

        # Critic pass returns regenerate on leak
        provider = MockProvider(responses=[])
        result = await run_critic_pass(
            provider=provider,
            proposed_question=leaking_question,
            plan=plan,
            role="pm",
            mode="metrics",
            asked_questions=[],
            hidden_root_cause=hidden_root_cause,
        )

        assert result.verdict == "regenerate"
        assert result.leaks_hidden_scenario_info is True
