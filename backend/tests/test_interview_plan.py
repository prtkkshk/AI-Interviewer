"""Unit tests for Phase 15: InterviewPlanState, coverage decision logic, classifier, rolling summary, and question dedup."""

from __future__ import annotations

import pytest

from app.ai.coverage_classifier import classify_turn_coverage
from app.ai.coverage_decision import (
    apply_coverage_decision,
    initialize_plan_for_session,
    select_next_coverage_target,
)
from app.ai.mock import MockProvider
from app.schemas.interview_plan import (
    CoverageClassificationItem,
    CoverageClassificationResult,
    CoverageStatus,
)
from app.services.dedup_service import check_question_duplicate, record_asked_question
from app.services.summary_service import (
    calculate_turns_tokens,
    get_bounded_generation_context,
    regenerate_rolling_summary,
    should_regenerate_summary,
)


def test_initialize_plan_dimensions() -> None:
    pm_plan = initialize_plan_for_session(role="pm", mode="product_sense", target_turns=5)
    assert len(pm_plan.coverage) >= 12
    assert "problem_framing" in pm_plan.coverage
    assert "user_understanding" in pm_plan.coverage
    assert "prioritization_logic" in pm_plan.coverage
    assert "metric_literacy" in pm_plan.coverage
    assert "structure" in pm_plan.coverage
    assert pm_plan.difficulty_level == 1
    assert pm_plan.turns_remaining_target == 5
    assert pm_plan.rolling_summary == ""

    # All dimensions unprobed initially
    for _dim_id, cov in pm_plan.coverage.items():
        assert cov.status == CoverageStatus.UNPROBED
        assert cov.turns == []

    ai_pm_plan = initialize_plan_for_session(role="ai_pm", mode="standard", target_turns=6)
    assert "ai_feasibility_awareness" in ai_pm_plan.coverage
    assert "ml_concept_fluency" in ai_pm_plan.coverage
    assert "evaluation_thinking" in ai_pm_plan.coverage
    assert "failure_mode_awareness" in ai_pm_plan.coverage
    assert ai_pm_plan.turns_remaining_target == 6


def test_apply_coverage_decision_pure_transitions() -> None:
    plan = initialize_plan_for_session(role="pm", mode="product_sense", target_turns=5)

    # Turn 1: Weak answer on problem_framing
    cls_t1 = CoverageClassificationResult(
        targeted_dimensions=[
            CoverageClassificationItem(
                dimension_id="problem_framing",
                assessed_quality="weak",
                evidence_snippet="I will build an AI feature immediately",
                reasoning="Jumped directly into solutions without defining user problem.",
            )
        ],
        turn_quality="weak",
        summary_of_answer="Candidate pitched an AI solution immediately.",
    )
    plan = apply_coverage_decision(plan, cls_t1, turn_index=1)
    assert plan.coverage["problem_framing"].status == CoverageStatus.PROBED_WEAK
    assert plan.coverage["problem_framing"].turns == [1]
    assert plan.turns_remaining_target == 4
    assert plan.consecutive_weak_turns == 1
    assert plan.difficulty_level == 1

    # Turn 2: Adequate answer on user_understanding
    cls_t2 = CoverageClassificationResult(
        targeted_dimensions=[
            CoverageClassificationItem(
                dimension_id="user_understanding",
                assessed_quality="adequate",
                evidence_snippet="Elderly users might have trouble reading small fonts",
                reasoning="Identified basic user constraint.",
            )
        ],
        turn_quality="adequate",
        summary_of_answer="Candidate identified elderly readability constraints.",
    )
    plan = apply_coverage_decision(plan, cls_t2, turn_index=2)
    assert plan.coverage["user_understanding"].status == CoverageStatus.PROBED_ADEQUATE
    assert plan.coverage["user_understanding"].turns == [2]
    assert plan.consecutive_weak_turns == 0  # Reset by adequate turn
    assert plan.turns_remaining_target == 3

    # Turn 3: Strong answer on problem_framing (re-evaluated and upgraded)
    cls_t3 = CoverageClassificationResult(
        targeted_dimensions=[
            CoverageClassificationItem(
                dimension_id="problem_framing",
                assessed_quality="strong",
                evidence_snippet="Let me clearly delineate between commute vs leisure riders",
                reasoning="Sharply framed distinct user segments and root problems.",
            )
        ],
        turn_quality="strong",
        summary_of_answer="Candidate structured problem framing cleanly.",
    )
    plan = apply_coverage_decision(plan, cls_t3, turn_index=3)
    assert plan.coverage["problem_framing"].status == CoverageStatus.PROBED_STRONG
    assert plan.coverage["problem_framing"].turns == [1, 3]
    assert plan.consecutive_strong_turns == 1
    assert plan.difficulty_level == 1

    # Turn 4: Another strong turn -> consecutive_strong tracked for DifficultyEngine
    cls_t4 = CoverageClassificationResult(
        targeted_dimensions=[
            CoverageClassificationItem(
                dimension_id="tradeoff_awareness",
                assessed_quality="strong",
                evidence_snippet="The tradeoff is latency vs infrastructure cost",
                reasoning="Proactively quantified architectural tradeoffs.",
            )
        ],
        turn_quality="strong",
        summary_of_answer="Candidate explained tradeoff dynamics.",
    )
    plan = apply_coverage_decision(plan, cls_t4, turn_index=4)
    assert plan.coverage["tradeoff_awareness"].status == CoverageStatus.PROBED_STRONG
    assert plan.consecutive_strong_turns == 2  # Tracked for DifficultyEngine
    assert plan.difficulty_level == 1  # Not changed by coverage_decision (Phase 4.1: DifficultyEngine)
    assert plan.turns_remaining_target == 1


def test_coverage_update_after_valid_demonstrated_dimension() -> None:
    """A valid demonstrated dimension is normalized and recorded; unknown ids are dropped."""
    plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
    cls = CoverageClassificationResult(
        targeted_dimensions=[
            # normalized alias (spaces + title case) must still resolve
            CoverageClassificationItem(dimension_id="Problem Framing", assessed_quality="strong"),
            # exact id
            CoverageClassificationItem(dimension_id="metric_literacy", assessed_quality="adequate"),
            # not in this rubric -> must be dropped, not added (no denominator inflation)
            CoverageClassificationItem(dimension_id="mind_reading", assessed_quality="strong"),
        ],
        turn_quality="strong",
    )
    before = len(plan.coverage)
    plan = apply_coverage_decision(plan, cls, turn_index=1)

    assert len(plan.coverage) == before  # unknown dimension did NOT expand the plan
    assert "mind_reading" not in plan.coverage
    assert plan.coverage["problem_framing"].status == CoverageStatus.PROBED_STRONG
    assert plan.coverage["problem_framing"].turns == [1]
    assert plan.coverage["metric_literacy"].status == CoverageStatus.PROBED_ADEQUATE


def test_select_next_coverage_target_prefers_weak_then_unprobed_then_adequate() -> None:
    plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)

    # All unprobed -> a role/mode-specific dimension is preferred over generic ones.
    first = select_next_coverage_target(plan)
    assert first is not None
    assert first not in {"structure", "communication", "relevance", "specificity", "reasoning"}

    # Mark everything adequate except one weak and one unprobed.
    for cov in plan.coverage.values():
        cov.status = CoverageStatus.PROBED_ADEQUATE
    plan.coverage["metric_literacy"].status = CoverageStatus.PROBED_WEAK
    plan.coverage["user_understanding"].status = CoverageStatus.UNPROBED

    assert select_next_coverage_target(plan) == "metric_literacy"  # weak wins
    plan.coverage["metric_literacy"].status = CoverageStatus.PROBED_STRONG
    assert select_next_coverage_target(plan) == "user_understanding"  # then unprobed
    plan.coverage["user_understanding"].status = CoverageStatus.PROBED_STRONG
    # Only adequate left -> deepen one of those
    nxt = select_next_coverage_target(plan)
    assert nxt is not None and plan.coverage[nxt].status == CoverageStatus.PROBED_ADEQUATE

    # Everything strong -> nothing left to advance to
    for cov in plan.coverage.values():
        cov.status = CoverageStatus.PROBED_STRONG
    assert select_next_coverage_target(plan) is None


def test_coverage_progresses_to_next_uncovered_dimension_across_turns() -> None:
    """Once a dimension is sufficiently covered, the deterministic target advances."""
    plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=6)
    seen: list[str] = []
    for turn in range(1, 6):
        target = select_next_coverage_target(plan)
        assert target is not None
        assert target not in seen, f"target {target!r} repeated after being covered"
        seen.append(target)
        plan = apply_coverage_decision(
            plan,
            CoverageClassificationResult(
                targeted_dimensions=[
                    CoverageClassificationItem(dimension_id=target, assessed_quality="strong")
                ],
                turn_quality="strong",
            ),
            turn_index=turn,
        )
        assert plan.coverage[target].status == CoverageStatus.PROBED_STRONG


def test_multi_turn_strong_persona_breadth_reaches_threshold() -> None:
    """A strong persona crediting 3-5 distinct dimensions per turn clears the 70% gate."""
    plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
    dims = list(plan.coverage.keys())
    per_turn = [dims[0:4], dims[4:8], dims[8:12]]
    for turn, chunk in enumerate(per_turn, start=1):
        plan = apply_coverage_decision(
            plan,
            CoverageClassificationResult(
                targeted_dimensions=[
                    CoverageClassificationItem(dimension_id=d, assessed_quality="strong")
                    for d in chunk
                ],
                turn_quality="strong",
            ),
            turn_index=turn,
        )
    probed = sum(1 for c in plan.coverage.values() if c.status != CoverageStatus.UNPROBED)
    assert probed / len(plan.coverage) >= 0.70


def test_target_dimensions_str_leads_with_mandatory_next_dimension() -> None:
    from app.ai.dynamic_interviewer import _get_target_dimensions_str

    plan = initialize_plan_for_session(role="pm", mode="standard", target_turns=5)
    plan.coverage["problem_framing"].status = CoverageStatus.PROBED_WEAK
    plan.coverage["structure"].status = CoverageStatus.PROBED_STRONG

    out = _get_target_dimensions_str(plan, None)
    assert "NEXT DIMENSION TO ADVANCE" in out
    # weak dimension is surfaced ahead of still-unprobed ones
    assert "problem_framing" in out
    # a already-strong dimension is not offered as a coverage need
    assert "structure" not in out.split("Other dimensions still needing coverage:")[-1]


def test_protect_strong_status_from_downgrade() -> None:
    plan = initialize_plan_for_session(role="pm", mode="product_sense", target_turns=5)

    # First turn proves strong
    cls_strong = CoverageClassificationResult(
        targeted_dimensions=[
            CoverageClassificationItem(
                dimension_id="prioritization_logic",
                assessed_quality="strong",
                evidence_snippet="Using RICE framework with clear impact multipliers",
                reasoning="Structured prioritization.",
            )
        ],
        turn_quality="strong",
    )
    plan = apply_coverage_decision(plan, cls_strong, turn_index=1)
    assert plan.coverage["prioritization_logic"].status == CoverageStatus.PROBED_STRONG

    # Later turn is merely adequate on the same dimension
    cls_adequate = CoverageClassificationResult(
        targeted_dimensions=[
            CoverageClassificationItem(
                dimension_id="prioritization_logic",
                assessed_quality="adequate",
                evidence_snippet="I would do feature A first because it is faster",
                reasoning="Basic prioritization.",
            )
        ],
        turn_quality="adequate",
    )
    plan = apply_coverage_decision(plan, cls_adequate, turn_index=2)
    # Status remains PROBED_STRONG, but turn 2 is appended to history
    assert plan.coverage["prioritization_logic"].status == CoverageStatus.PROBED_STRONG
    assert plan.coverage["prioritization_logic"].turns == [1, 2]


@pytest.mark.asyncio
async def test_coverage_classifier_call() -> None:
    plan = initialize_plan_for_session(role="pm", mode="product_sense", target_turns=5)
    mock_json = (
        '{"targeted_dimensions": ['
        '{"dimension_id": "problem_framing", "assessed_quality": "strong", '
        '"evidence_snippet": "First, let us define who the tier-2 commuter is", "confidence": 0.95, '
        '"reasoning": "Clear persona segmentation."}'
        '], "turn_quality": "strong", "summary_of_answer": "Candidate defined user segments."}'
    )
    mock_provider = MockProvider(responses=[mock_json])

    result = await classify_turn_coverage(
        provider=mock_provider,
        plan=plan,
        question="How would you address tier-2 retention?",
        answer="First, let us define who the tier-2 commuter is before choosing a feature.",
        role="pm",
        mode="product_sense",
    )

    assert len(result.targeted_dimensions) == 1
    assert result.targeted_dimensions[0].dimension_id == "problem_framing"
    assert result.targeted_dimensions[0].assessed_quality == "strong"
    assert result.turn_quality == "strong"


def test_rolling_summary_budget_threshold() -> None:
    # Short turns (under 800 token budget)
    short_turns = [
        {"index": 1, "question_text": "Short question?", "answer_text": "Short answer."},
        {"index": 2, "question_text": "Another question?", "answer_text": "Another answer."},
    ]
    tokens = calculate_turns_tokens(short_turns)
    assert tokens < 100
    assert not should_regenerate_summary(short_turns, token_budget=800)

    # Long turns exceeding 800 token budget (~3200 characters)
    long_answer = (
        "Detailed explanation with multiple paragraphs of tradeoffs and architecture. " * 30
    )
    long_turns = [
        {"index": 1, "question_text": "Detailed question 1", "answer_text": long_answer},
        {"index": 2, "question_text": "Detailed question 2", "answer_text": long_answer},
    ]
    long_tokens = calculate_turns_tokens(long_turns)
    assert long_tokens > 800
    assert should_regenerate_summary(long_turns, token_budget=800)

    # Bounded context trimmer keeps recent turns and attaches rolling summary
    summary_text = (
        "Candidate previously designed a two-sided marketplace for elderly grocery delivery."
    )
    bounded_summary, recent_turns = get_bounded_generation_context(
        long_turns,
        rolling_summary=summary_text,
        token_budget=800,
        min_recent_turns=1,
    )
    assert bounded_summary == summary_text
    assert len(recent_turns) == 1
    assert recent_turns[0]["index"] == 2


@pytest.mark.asyncio
async def test_rolling_summary_regeneration_call() -> None:
    mock_json = '{"summary": "Candidate structured grocery delivery for elderly users focusing on phone OTP login and high-contrast UI."}'
    mock_provider = MockProvider(responses=[mock_json])

    turns = [
        {
            "index": 1,
            "question_text": "Design grocery delivery for seniors.",
            "answer_text": "I focus on large typography and simplified payments.",
        }
    ]

    new_summary = await regenerate_rolling_summary(
        provider=mock_provider,
        existing_summary="",
        turns_to_fold=turns,
        role="pm",
        mode="product_sense",
    )
    assert "grocery delivery for elderly" in new_summary
    assert len(new_summary) > 20


@pytest.mark.asyncio
async def test_dedup_similarity_check() -> None:
    mock_provider = MockProvider()
    plan = initialize_plan_for_session(role="pm", mode="metrics", target_turns=5)

    # Record first question
    q1 = "How would you investigate the 10% drop in mobile checkout conversion rate?"
    plan = await record_asked_question(plan, q1, turn_index=1, provider=mock_provider)
    assert len(plan.asked_fingerprints) == 1
    assert plan.asked_fingerprints[0].embedding is not None

    # Check identical question
    is_dup, score, matched = await check_question_duplicate(
        candidate_question="How would you investigate the 10% drop in mobile checkout conversion rate?",
        asked_fingerprints=plan.asked_fingerprints,
        provider=mock_provider,
        threshold=0.85,
    )
    assert is_dup is True
    assert score >= 0.99
    assert matched is not None
    assert matched.turn_index == 1

    # Check completely distinct question
    is_dup_distinct, score_distinct, _ = await check_question_duplicate(
        candidate_question="Design a collaborative whiteboard canvas for remote enterprise teams.",
        asked_fingerprints=plan.asked_fingerprints,
        provider=mock_provider,
        threshold=0.85,
    )
    # Distinct question has low similarity
    assert is_dup_distinct is False


def test_simulated_multi_turn_session_lifecycle() -> None:
    """Simulates a 5-turn session verifying state evolution turn by turn."""
    plan = initialize_plan_for_session(role="pm", mode="product_sense", target_turns=5)

    # Simulated Turns & Outcomes:
    turn_script = [
        (
            1,
            CoverageClassificationResult(
                targeted_dimensions=[
                    CoverageClassificationItem(
                        dimension_id="problem_framing", assessed_quality="strong"
                    )
                ],
                turn_quality="strong",
                summary_of_answer="Strong problem scoping.",
            ),
        ),
        (
            2,
            CoverageClassificationResult(
                targeted_dimensions=[
                    CoverageClassificationItem(
                        dimension_id="user_understanding", assessed_quality="strong"
                    )
                ],
                turn_quality="strong",
                summary_of_answer="Strong user persona breakdown.",
            ),
        ),
        (
            3,
            CoverageClassificationResult(
                targeted_dimensions=[
                    CoverageClassificationItem(
                        dimension_id="metric_literacy", assessed_quality="weak"
                    )
                ],
                turn_quality="weak",
                summary_of_answer="Struggled to define North Star metric.",
            ),
        ),
        (
            4,
            CoverageClassificationResult(
                targeted_dimensions=[
                    CoverageClassificationItem(
                        dimension_id="tradeoff_awareness", assessed_quality="adequate"
                    )
                ],
                turn_quality="adequate",
                summary_of_answer="Covered core tradeoffs.",
            ),
        ),
        (
            5,
            CoverageClassificationResult(
                targeted_dimensions=[
                    CoverageClassificationItem(
                        dimension_id="prioritization_logic", assessed_quality="strong"
                    )
                ],
                turn_quality="strong",
                summary_of_answer="Applied RICE prioritization.",
            ),
        ),
    ]

    history_snapshots = []
    for turn_idx, classification in turn_script:
        plan = apply_coverage_decision(plan, classification, turn_index=turn_idx)
        history_snapshots.append(
            {
                "turn": turn_idx,
                "turns_remaining": plan.turns_remaining_target,
                "difficulty": plan.difficulty_level,
                "total_covered": plan.total_turns_covered,
                "problem_framing": plan.coverage["problem_framing"].status.value,
                "metric_literacy": plan.coverage["metric_literacy"].status.value,
                "prioritization_logic": plan.coverage["prioritization_logic"].status.value,
            }
        )

    # Assertions on final state:
    assert plan.total_turns_covered == 5
    assert plan.turns_remaining_target == 0
    assert plan.coverage["problem_framing"].status == CoverageStatus.PROBED_STRONG
    assert plan.coverage["user_understanding"].status == CoverageStatus.PROBED_STRONG
    assert plan.coverage["metric_literacy"].status == CoverageStatus.PROBED_WEAK
    assert plan.coverage["prioritization_logic"].status == CoverageStatus.PROBED_STRONG

    # Difficulty level is NOT changed by coverage_decision (Phase 4.1: DifficultyEngine)
    # Consecutive counters ARE tracked for DifficultyEngine oscillation protection
    assert history_snapshots[0]["difficulty"] == 1
    assert history_snapshots[1]["difficulty"] == 1  # Unchanged: difficulty managed by DifficultyEngine
