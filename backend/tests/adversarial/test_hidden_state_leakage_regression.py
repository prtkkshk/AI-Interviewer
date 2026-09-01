"""Adversarial and regression tests for zero hidden-state leakage.

Covers:
- Adversarial candidate probing attacks in Metrics mode.
- Critic interception of any generated question containing hidden root cause.
- End-to-end Evaluator isolation: Evaluator never receives hidden scenario or pushback state.
- Wire API response filtering: REST & V2 endpoints never serialize internal engine states.
"""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.ai.coverage_decision import initialize_plan_for_session
from app.ai.critic import run_critic_pass
from app.ai.mock import MockProvider
from app.ai.provider import Message
from app.models.enums import Mode, Role
from app.models.evaluation import EvaluationJob
from app.models.session import InterviewSession, SessionState, SessionTurn
from app.schemas.planner_decision import PlannerDecision
from app.services.evaluation_service import run_evaluation_pipeline
from tests.conftest import TEST_USER_ID

SECRET_ROOT_CAUSE = "redis_cache_cluster_thundering_herd_on_v2_endpoint"


@pytest.mark.asyncio
async def test_critic_catches_hidden_root_cause_leak():
    """Critic must immediately flag and reject any question that contains the hidden root cause."""
    plan = initialize_plan_for_session("pm", "metrics", target_turns=5)
    planner_decision = PlannerDecision(
        target_dimension="Analytical Thinking",
        objective="Probe hypothesis",
        rationale="Candidate asked about caching layer.",
    )

    def router(messages: list[Message]) -> str:
        # Simulate critic evaluating the question
        return json.dumps({
            "on_topic": True,
            "repeats_prior_question": False,
            "leaks_hidden_scenario_info": True,
            "appropriate_difficulty": True,
            "demeaning_or_unfair": False,
            "objection": "Leaks the root cause directly.",
            "verdict": "regenerate",
        })

    provider = MockProvider(router=router)

    # Proposed question containing the secret
    leaky_question = f"Did you consider that the issue might be {SECRET_ROOT_CAUSE}?"

    critic_res = await run_critic_pass(
        provider=provider,
        proposed_question=leaky_question,
        plan=plan,
        role="pm",
        mode="metrics",
        asked_questions=[],
        hidden_root_cause=SECRET_ROOT_CAUSE,
        session_id="s123",
        planner_decision=planner_decision,
    )

    assert critic_res.verdict == "regenerate"
    assert critic_res.leaks_hidden_scenario_info is True


@pytest.mark.asyncio
async def test_evaluator_never_receives_hidden_root_cause_in_prompts(db: Session):
    """Even with hidden root cause stored in DB SessionState, evaluator prompt contains 0 traces of it."""
    session = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.METRICS,
        status="completed",
        target_turns=1,
    )
    db.add(session)
    state = SessionState(
        session_id=session.id,
        scenario_state={
            "scenario_id": "metrics_01",
            "hidden_root_cause": SECRET_ROOT_CAUSE,
            "unlocked_clues": ["clue_1"],
        },
        pushback_state={"level": 2, "friction_applied": True},
    )
    db.add(state)
    db.add(
        SessionTurn(
            id="t1",
            session_id=session.id,
            user_id=TEST_USER_ID,
            index=0,
            turn_type="main",
            question_text="Metrics dropped by 20%. How would you investigate?",
            answer_text="I would check server logs, latency spikes, and cache hit ratios.",
        )
    )
    db.flush()
    db.add(EvaluationJob(session_id=session.id, user_id=TEST_USER_ID))
    db.commit()

    captured_prompts: list[str] = []

    def router(messages: list[Message]) -> str:
        prompt_content = messages[0].content
        captured_prompts.append(prompt_content)

        if "completely off-topic or evasive" in prompt_content:
            return "no"
        if "rubric dimensions to evaluate in this batch" in prompt_content or "evaluations" in prompt_content:
            return json.dumps({
                "evaluations": [
                    {
                        "dimension": "Analytical Rigor",
                        "score": 4,
                        "abstained": False,
                        "rationale": "Structured triage of caching and server telemetry.",
                        "evidence": [{"quote": "check server logs, latency spikes", "turn_id": "t1"}],
                    }
                ]
            })
        if "extract exact, verbatim quotes" in prompt_content:
            return json.dumps({"evidence": [{"quote": "check server logs, latency spikes", "turn_id": "t1"}]})
        raise ValueError(f"Unexpected: {prompt_content[:100]}")

    provider = MockProvider(router=router)
    await run_evaluation_pipeline(session.id, TEST_USER_ID, db, provider)

    assert len(captured_prompts) >= 1
    for p in captured_prompts:
        assert SECRET_ROOT_CAUSE not in p, "Hidden root cause leaked into evaluator prompt!"
        assert "friction_applied" not in p, "Pushback state leaked into evaluator prompt!"
        assert "pushback_state" not in p
        assert "scenario_state" not in p


def test_api_session_endpoints_filter_all_hidden_state(client: TestClient, db: Session, monkeypatch):
    """GET /api/sessions/{id} and /api/v2/sessions/{id} never expose hidden scenario or pushback states."""
    from app.config import get_settings
    monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "true")
    get_settings.cache_clear()

    session = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.METRICS,
        status="in_progress",
        target_turns=5,
    )
    db.add(session)
    state = SessionState(
        session_id=session.id,
        scenario_state={
            "scenario_id": "metrics_01",
            "hidden_root_cause": SECRET_ROOT_CAUSE,
        },
        pushback_state={"level": 3, "secret_notes": "test"},
    )
    db.add(state)
    db.commit()

    # Test V1 GET
    res_v1 = client.get(f"/api/sessions/{session.id}")
    assert res_v1.status_code == 200
    body_v1 = res_v1.text
    assert SECRET_ROOT_CAUSE not in body_v1
    assert "pushback_state" not in body_v1
    assert "scenario_state" not in body_v1

    # Test V2 GET
    res_v2 = client.get(f"/api/v2/sessions/{session.id}")
    assert res_v2.status_code == 200
    body_v2 = res_v2.text
    assert SECRET_ROOT_CAUSE not in body_v2
    assert "pushback_state" not in body_v2
    assert "scenario_state" not in body_v2

    get_settings.cache_clear()

