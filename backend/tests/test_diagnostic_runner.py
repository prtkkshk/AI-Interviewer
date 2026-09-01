"""Unit tests for Phase 9.2.5A Coverage and Critic Diagnostic runner."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from app.ai.mock import MockProvider
from app.ai.provider import Message
from app.models.enums import Mode, Role
from scripts.diagnose_coverage_critic import (
    build_throwaway_db,
    categorize_critic_objection,
    compile_diagnostic_summary,
    generate_markdown_report,
    run_diagnostic_session,
)


def test_categorize_critic_objection():
    assert categorize_critic_objection("Question repeats earlier query on user segmentation") == "repetition"
    assert categorize_critic_objection("Too complex for an entry-level fresher difficulty level 1") == "difficulty"
    assert categorize_critic_objection("Violates probing depth policy") == "probing_policy"
    assert categorize_critic_objection("Does not investigate target dimension problem_framing") == "planner_alignment"
    assert categorize_critic_objection("Question is off-topic for PM role") == "relevance"
    assert categorize_critic_objection("Contains patronizing or demeaning phrasing") == "demeaning"
    assert categorize_critic_objection("Leaks hidden root cause") == "leak"
    assert categorize_critic_objection("Random unclassified error") == "other"


@pytest.mark.asyncio
async def test_diagnostic_session_mock_execution():
    db = build_throwaway_db()

    def router(messages: list[Message]) -> str:
        content = messages[0].content
        if "persona_" in content:
            return "I would structure this problem by defining user segments, setting north star metrics, and evaluating latency vs accuracy tradeoffs."
        if "classifier_coverage" in content or "competency dimensions" in content:
            return json.dumps(
                {
                    "targeted_dimensions": [
                        {
                            "dimension_id": "structure",
                            "assessed_quality": "strong",
                            "evidence_snippet": "defining user segments, setting north star metrics",
                            "confidence": 1.0,
                            "reasoning": "Provided clear structured breakdown.",
                        },
                        {
                            "dimension_id": "metric_literacy",
                            "assessed_quality": "strong",
                            "evidence_snippet": "setting north star metrics",
                            "confidence": 1.0,
                            "reasoning": "Specified metrics framework.",
                        },
                    ],
                    "turn_quality": "strong",
                    "summary_of_answer": "Structured response with metric goals and tradeoffs.",
                }
            )
        if "critic" in content or "interviewer_critic" in content:
            return json.dumps(
                {
                    "on_topic": True,
                    "repeats_prior_question": False,
                    "leaks_hidden_scenario_info": False,
                    "appropriate_difficulty": True,
                    "demeaning_or_unfair": False,
                    "planner_alignment": True,
                    "probing_policy_alignment": True,
                    "objection": "",
                    "verdict": "pass",
                }
            )
        if "interviewer_dynamic" in content:
            return json.dumps(
                {
                    "question_text": "How would you prioritize between retention metrics and acquisition spend?",
                    "move": "probe_tradeoff",
                    "targets_dimension": "prioritization_logic",
                    "rationale": "Directly probes prioritization framework under constraint.",
                }
            )
        return "What metrics would you prioritize?"

    import hashlib

    def mock_embed(texts: list[str], **kwargs) -> list[list[float]]:
        vecs = []
        for t in texts:
            h = int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16)
            # 8-dimensional unit-like vector
            v = [((h >> (i * 4)) & 0xF) / 15.0 for i in range(8)]
            norm = sum(x**2 for x in v) ** 0.5 or 1.0
            vecs.append([x / norm for x in v])
        return vecs

    provider = MockProvider(router=router)
    provider.embed = AsyncMock(side_effect=mock_embed)

    result = await run_diagnostic_session(
        db=db,
        provider=provider,
        persona="strong",
        role=Role.PM,
        mode=Mode.STANDARD,
        target_turns=3,
        case_timeout_s=30.0,
    )

    assert result["status"] == "completed"
    assert result["turns_completed"] == 3
    assert len(result["turns_trace"]) == 3
    assert result["final_coverage_rate"] > 0.0
    assert result["total_rubric_dimensions"] == 12
    assert "structure" in result["final_probed_dimensions"]
    assert "metric_literacy" in result["final_probed_dimensions"]

    # Verify per-turn telemetry structure
    t0 = result["turns_trace"][0]
    assert "candidate_answer" in t0
    assert "coverage_classification" in t0
    assert "coverage_state_transition" in t0
    assert "next_target_selection" in t0
    assert t0["coverage_classification"]["turn_quality"] == "strong"

    # Verify compilation into diagnostic summary
    summary = compile_diagnostic_summary(
        session_results=[result],
        start_time_iso="2026-08-27T00:00:00Z",
        total_duration_s=5.0,
        model_info={"model_profile": "mock", "resolved_model_name": "mock-v1", "provider_type": "mock"},
    )
    assert summary["summary_counts"]["completed_sessions"] == 1
    assert summary["target_metrics"]["coverage_completion_strong"]["value"] > 0.0

    # Verify Markdown generation
    md = generate_markdown_report(summary)
    assert "# Long-Run Coverage and Critic Diagnostic Report" in md
    assert "The Mathematical Denominator Mismatch" in md
