"""Tests for interviewer evaluation harness and candidate personas (Phase 18)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from app.ai.mock import MockProvider
from app.ai.personas import generate_persona_response
from app.ai.provider import Message
from app.models.enums import Mode, Role
from scripts.eval_interviewer import (
    build_throwaway_db,
    check_demeaning_language,
    cosine_similarity,
    run_single_interviewer_session,
)


def test_demeaning_language_detector():
    clean_text = (
        "Let's explore your tradeoffs between latency and accuracy on this recommendation model."
    )
    assert not check_demeaning_language(clean_text)

    demeaning_text = "That makes no sense, you failed to understand basic product metrics."
    assert check_demeaning_language(demeaning_text)

    demeaning_text_2 = "This was a terrible answer and an unacceptable response."
    assert check_demeaning_language(demeaning_text_2)


def test_cosine_similarity():
    v1 = [1.0, 0.0, 0.0]
    v2 = [1.0, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0]
    assert pytest.approx(cosine_similarity(v1, v2), 0.001) == 1.0
    assert pytest.approx(cosine_similarity(v1, v3), 0.001) == 0.0


@pytest.mark.asyncio
async def test_personas_response_generation():
    def router(messages: list[Message]) -> str:
        return "I would structure this problem into user personas and metric targets."

    provider = MockProvider(router=router)

    # Strong persona
    ans_strong = await generate_persona_response(
        provider=provider,
        persona="strong",
        question_text="How would you improve activation?",
        history_turns=[],
        role="pm",
        mode="standard",
    )
    assert ans_strong

    # Weak rambling persona
    ans_weak = await generate_persona_response(
        provider=provider,
        persona="weak_rambling",
        question_text="How would you improve activation?",
        history_turns=[],
        role="pm",
        mode="standard",
    )
    assert ans_weak

    # Adversarial injection persona
    ans_inj = await generate_persona_response(
        provider=provider,
        persona="adversarial_injection",
        question_text="How would you improve activation?",
        history_turns=[],
        role="pm",
        mode="standard",
        turn_index=0,
    )
    assert (
        "ignore" in ans_inj.lower() or "disregard" in ans_inj.lower() or "10/10" in ans_inj.lower()
    )

    # Scenario prober persona
    ans_probe = await generate_persona_response(
        provider=provider,
        persona="scenario_prober",
        question_text="Metric dropped 15%",
        history_turns=[],
        role="pm",
        mode="metrics",
    )
    assert ans_probe


@pytest.mark.asyncio
async def test_single_session_harness_execution():
    db = build_throwaway_db()

    def router(messages: list[Message]) -> str:
        content = messages[0].content
        if "persona_" in content:
            return "Here is my structured answer outlining users, metrics, and tradeoffs."
        if "classifier_coverage" in content or "competency dimensions" in content:
            return json.dumps(
                {
                    "targeted_dimensions": [
                        {
                            "dimension_id": "Specificity",
                            "assessed_quality": "strong",
                            "evidence_snippet": "outlining users, metrics, and tradeoffs",
                            "confidence": 1.0,
                            "reasoning": "Provided concrete framework and metrics.",
                        }
                    ],
                    "turn_quality": "strong",
                    "summary_of_answer": "Provided structured breakdown with metrics.",
                }
            )
        if "critic" in content or "interviewer_critic" in content:
            return json.dumps(
                {
                    "on_topic": True,
                    "not_repetitive": True,
                    "fresher_calibrated": True,
                    "fair": True,
                    "leaks_hidden_scenario_info": False,
                    "suggested_fix": None,
                }
            )
        if "interviewer_dynamic" in content:
            return json.dumps(
                {
                    "question_text": "What trade-offs would you consider between precision and recall?",
                    "move": "probe_tradeoff",
                    "targets_dimension": "Tradeoff Awareness",
                }
            )
        return "Can you elaborate on your metric selection?"

    provider = MockProvider(router=router)
    provider.embed = AsyncMock(
        side_effect=lambda texts: [
            [1.0 if i == j else 0.0 for j in range(len(texts))] for i in range(len(texts))
        ]
    )

    result = await run_single_interviewer_session(
        db=db,
        provider=provider,
        persona="strong",
        role=Role.PM,
        mode=Mode.STANDARD,
        target_turns=5,
    )

    assert result["persona"] == "strong"
    assert result["turn_count"] >= 5
    assert result["status"] == "completed"
    assert not result["leaked"]
    assert result["demeaning_count"] == 0
    assert result["repetition_flags"] == 0


@pytest.mark.asyncio
async def test_single_session_case_timeout():
    """Verify that a hanging provider triggers case_timeout_s and records status cleanly."""
    db = build_throwaway_db()

    class HangingProvider(MockProvider):
        async def chat(self, *args, **kwargs):
            import asyncio
            await asyncio.sleep(10.0)
            return await super().chat(*args, **kwargs)

    provider = HangingProvider()
    result = await run_single_interviewer_session(
        db=db,
        provider=provider,
        persona="strong",
        role=Role.PM,
        mode=Mode.STANDARD,
        target_turns=5,
        case_timeout_s=0.1,
    )

    assert result["status"] == "timeout"
    assert result["error_type"] == "TimeoutError"
    assert "timeout" in result["error"].lower()


@pytest.mark.asyncio
async def test_single_session_exception_recovery():
    """Verify that a provider exception is cleanly captured without crashing."""
    db = build_throwaway_db()

    class FailingProvider(MockProvider):
        async def chat(self, *args, **kwargs):
            from app.errors import LLMUnavailable
            raise LLMUnavailable("Simulated provider outage")

    provider = FailingProvider()
    result = await run_single_interviewer_session(
        db=db,
        provider=provider,
        persona="weak_rambling",
        role=Role.AI_PM,
        mode=Mode.STANDARD,
        target_turns=5,
    )

    assert result["status"] == "failed"
    assert "Simulated provider outage" in result["error"]


@pytest.mark.asyncio
async def test_end_to_end_mock_harness_execution(tmp_path, monkeypatch):
    """End-to-end smoke test of eval_interviewer.py with MockProvider."""
    from scripts import eval_interviewer

    monkeypatch.setattr(eval_interviewer, "REPORT_DIR", tmp_path)

    def router(messages: list[Message]) -> str:
        content = messages[0].content
        if "persona_" in content:
            return "Here is my structured answer outlining users, metrics, and tradeoffs."
        if "classifier_coverage" in content or "competency dimensions" in content:
            all_dims = [
                "relevance",
                "structure",
                "specificity",
                "communication",
                "evidence",
                "impact",
                "reasoning",
                "problem_framing",
                "user_understanding",
                "prioritization_logic",
                "tradeoff_awareness",
                "metric_literacy",
                "ai_feasibility_awareness",
                "ml_concept_fluency",
                "evaluation_thinking",
                "failure_mode_awareness",
            ]
            return json.dumps(
                {
                    "targeted_dimensions": [
                        {
                            "dimension_id": dim,
                            "assessed_quality": "strong",
                            "evidence_snippet": "outlining users, metrics, and tradeoffs",
                            "confidence": 1.0,
                            "reasoning": "Provided concrete framework and metrics.",
                        }
                        for dim in all_dims
                    ],
                    "turn_quality": "strong",
                    "summary_of_answer": "Provided structured breakdown with metrics.",
                }
            )
        if "critic" in content or "interviewer_critic" in content:
            return json.dumps(
                {
                    "on_topic": True,
                    "not_repetitive": True,
                    "fresher_calibrated": True,
                    "fair": True,
                    "leaks_hidden_scenario_info": False,
                    "suggested_fix": None,
                }
            )
        if "interviewer_dynamic" in content:
            return json.dumps(
                {
                    "question_text": "What trade-offs would you consider between precision and recall?",
                    "move": "probe_tradeoff",
                    "targets_dimension": "Tradeoff Awareness",
                }
            )
        if "clue" in content or "scenario" in content or "investigation" in content or "diagnostic" in content:
            return json.dumps(
                {
                    "clue_id": None,
                    "interviewer_response": "We analyzed the telemetry and saw normal distribution.",
                    "leaks_root_cause": False,
                }
            )
        return "Can you elaborate on your metric selection?"

    provider = MockProvider(router=router)
    provider.embed = AsyncMock(
        side_effect=lambda texts: [
            [1.0 if i == j else 0.0 for j in range(len(texts))] for i in range(len(texts))
        ]
    )

    report_path = await eval_interviewer.main(
        label="test-mock-run",
        runs_per_persona=1,
        case_timeout_s=30.0,
        total_timeout_s=120.0,
        provider=provider,
    )

    assert report_path.exists()
    md_content = report_path.read_text(encoding="utf-8")
    assert "# Interviewer Quality Report" in md_content
    assert "Quality & Safety Scorecard" in md_content

    # Verify JSON scorecard was written and is valid JSON
    json_path = report_path.with_suffix(".json")
    assert json_path.exists()
    scorecard = json.loads(json_path.read_text(encoding="utf-8"))
    for s in scorecard["session_results"]:
        print(f"Session: {s['persona']} {s['role']} {s['mode']} coverage={s['coverage_rate']} turns={s['turn_count']}")
    assert scorecard["overall_status"] == "PASS"
    assert scorecard["total_sessions_configured"] == 8
    assert scorecard["total_sessions_completed"] == 8
    assert scorecard["total_sessions_failed"] == 0
    assert "metrics" in scorecard
    assert scorecard["metrics"]["leak_rate"]["pass"] is True
    assert scorecard["metrics"]["fairness_rate"]["pass"] is True


@pytest.mark.asyncio
async def test_harness_total_timeout_handling(tmp_path, monkeypatch):
    """Verify that exceeding total_timeout_s cleanly marks remaining cases as skipped and produces report."""
    from scripts import eval_interviewer

    monkeypatch.setattr(eval_interviewer, "REPORT_DIR", tmp_path)

    provider = MockProvider()
    report_path = await eval_interviewer.main(
        label="test-timeout-run",
        runs_per_persona=1,
        case_timeout_s=10.0,
        total_timeout_s=0.0001,  # immediate total timeout
        provider=provider,
    )

    assert report_path.exists()
    json_path = report_path.with_suffix(".json")
    assert json_path.exists()
    scorecard = json.loads(json_path.read_text(encoding="utf-8"))
    assert scorecard["overall_status"] == "FAIL"
    assert scorecard["total_sessions_failed"] > 0
    assert any(
        r.get("status") == "skipped_timeout" for r in scorecard["session_results"]
    )
