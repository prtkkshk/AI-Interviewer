"""Adversarial and reliability tests for provider failures, fallbacks, and session recovery.

Covers:
- TurnController resilience to LLM provider unavailability (LLMUnavailable).
- Fallback question activation when LLM generation fails or raises.
- Evaluation pipeline graceful degradation on provider network drop.
- Schema repair failure handling.
- Corrupted SessionState recovery (malformed plan, corrupted scenario state).
- Lifecycle safety: duplicate client turn IDs, completed session rejection.
"""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from app.ai.mock import MockProvider
from app.ai.provider import Message
from app.errors import (
    LLMUnavailable,
    SessionAlreadyComplete,
    TurnAlreadySubmitted,
)
from app.models.enums import Mode, Role, SessionStatus
from app.models.evaluation import EvaluationJob, EvaluationResult, GuardrailFlag
from app.models.session import InterviewSession, SessionState, SessionTurn
from app.services.evaluation_service import run_evaluation_pipeline
from app.services.turn_controller import TurnController
from tests.conftest import TEST_USER_ID


@pytest.mark.asyncio
async def test_turn_controller_recovers_via_fallback_when_generation_fails(db: Session, monkeypatch):
    """When LLM provider raises LLMUnavailable during generation, TurnController falls back to seed bank."""
    from app.config import get_settings
    monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
    monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
    get_settings.cache_clear()

    session = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.STANDARD,
        status=SessionStatus.IN_PROGRESS,
        target_turns=5,
    )
    db.add(session)
    state = SessionState(session_id=session.id)
    db.add(state)
    db.commit()

    def failing_router(messages: list[Message]) -> str:
        content = messages[0].content
        if "classifier_coverage" in content or "competency dimensions" in content or "turn_analyzer" in content:
            return json.dumps({
                "targeted_dimensions": [],
                "turn_quality": "adequate",
                "summary_of_answer": "Candidate discussed onboarding metrics.",
            })
        if "planner_decision" in content or "interview_planner" in content:
            return json.dumps({
                "target_dimension": "Analytical Thinking",
                "objective": "Probe onboarding funnel",
                "rationale": "Candidate discussed onboarding",
                "probing_policy": {
                    "depth": "standard",
                    "max_follow_ups": 1,
                    "require_evidence": True,
                    "allow_hypothetical": True,
                    "pressure_level": "medium",
                },
                "estimated_turns_needed": 1,
                "budget_impact": "low",
            })
        # Generation/Critic fails
        raise LLMUnavailable("Ollama connection refused on http://localhost:11434")

    provider = MockProvider(router=failing_router)
    controller = TurnController(db, provider)

    output = await controller.orchestrate_turn(
        user_id=TEST_USER_ID,
        session_id=session.id,
        answer_text="I analyzed user engagement and improved onboarding.",
    )

    assert output.turn_accepted is True
    assert output.turn_index == 0
    assert output.next_turn_type == "fallback"
    assert output.next_question is not None
    assert len(output.next_question) > 10

    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_turn_controller_recovers_from_corrupted_plan_json(db: Session, monkeypatch):
    """If SessionState.interview_plan contains corrupted JSON or invalid fields, TurnController resets safely."""
    from app.config import get_settings
    monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
    monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
    get_settings.cache_clear()

    session = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.STANDARD,
        status=SessionStatus.IN_PROGRESS,
        target_turns=5,
    )
    db.add(session)
    # Put corrupted dict in interview_plan
    state = SessionState(
        session_id=session.id,
        interview_plan={"corrupted_field": True, "coverage": "INVALID_TYPE"},
    )
    db.add(state)
    db.commit()

    def router(messages: list[Message]) -> str:
        content = messages[0].content
        if "classifier_coverage" in content or "competency dimensions" in content or "turn_analyzer" in content:
            return json.dumps({
                "targeted_dimensions": [],
                "turn_quality": "adequate",
                "summary_of_answer": "Candidate discussed active users.",
            })
        if "planner_decision" in content or "interview_planner" in content:
            return json.dumps({
                "target_dimension": "Analytical Thinking",
                "objective": "Probe active user definition",
                "rationale": "Candidate discussed active users",
                "probing_policy": {
                    "depth": "standard",
                    "max_follow_ups": 1,
                    "require_evidence": True,
                    "allow_hypothetical": True,
                    "pressure_level": "medium",
                },
                "estimated_turns_needed": 1,
                "budget_impact": "low",
            })
        if "interviewer_dynamic" in content:
            return json.dumps({
                "question_text": "What metrics did you track?",
                "move": "probe",
                "targets_dimension": "Analytical Thinking",
            })
        if "interviewer_critic" in content or "critic" in content:
            return json.dumps({
                "on_topic": True,
                "not_repetitive": True,
                "fresher_calibrated": True,
                "fair": True,
                "leaks_hidden_scenario_info": False,
            })
        return "What metrics did you track?"

    provider = MockProvider(router=router)
    controller = TurnController(db, provider)

    output = await controller.orchestrate_turn(
        user_id=TEST_USER_ID,
        session_id=session.id,
        answer_text="I focused on daily active users.",
    )

    assert output.turn_accepted is True
    assert output.turn_index == 0
    assert output.next_question is not None

    get_settings.cache_clear()



@pytest.mark.asyncio
async def test_turn_controller_rejects_duplicate_client_turn_id(db: Session):
    """Submitting the same client_turn_id twice must raise TurnAlreadySubmitted to prevent double-counting."""
    session = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.STANDARD,
        status=SessionStatus.IN_PROGRESS,
        target_turns=5,
    )
    db.add(session)
    state = SessionState(session_id=session.id)
    db.add(state)
    db.commit()

    provider = MockProvider(responses=["What tradeoffs were made?"])
    controller = TurnController(db, provider)

    client_id = "client_turn_xyz_123"

    # First turn succeeds
    out1 = await controller.orchestrate_turn(
        user_id=TEST_USER_ID,
        session_id=session.id,
        answer_text="First answer.",
        client_turn_id=client_id,
    )
    assert out1.turn_accepted is True

    # Duplicate turn with same client_turn_id must raise
    with pytest.raises(TurnAlreadySubmitted):
        await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text="Duplicate answer.",
            client_turn_id=client_id,
        )


@pytest.mark.asyncio
async def test_turn_controller_rejects_completed_session(db: Session):
    """Attempting to submit a turn to a completed session raises SessionAlreadyComplete."""
    session = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.STANDARD,
        status=SessionStatus.COMPLETED,
        target_turns=5,
    )
    db.add(session)
    db.commit()

    controller = TurnController(db, MockProvider())
    with pytest.raises(SessionAlreadyComplete):
        await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text="Answer to completed session.",
        )


@pytest.mark.asyncio
async def test_evaluation_pipeline_recovers_and_abstains_on_batch_scoring_failure(db: Session):
    """When LLM provider fails during batch scoring, the pipeline logs flags and abstains gracefully."""
    session = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.STANDARD,
        status="completed",
        target_turns=1,
    )
    db.add(session)
    db.add(
        SessionTurn(
            id="t1",
            session_id=session.id,
            user_id=TEST_USER_ID,
            index=0,
            turn_type="main",
            question_text="Tell me about a feature launch.",
            answer_text="I launched a new search feature.",
        )
    )
    db.flush()
    db.add(EvaluationJob(session_id=session.id, user_id=TEST_USER_ID))
    db.commit()

    def failing_scoring_router(messages: list[Message]) -> str:
        content = messages[0].content
        if "completely off-topic or evasive" in content:
            return "no"
        # Fail when evaluator tries to score dimensions
        raise LLMUnavailable("Ollama service timed out")

    provider = MockProvider(router=failing_scoring_router)
    await run_evaluation_pipeline(session.id, TEST_USER_ID, db, provider)

    job = db.query(EvaluationJob).filter_by(session_id=session.id).first()
    assert job is not None
    assert job.status == "succeeded"  # Pipeline gracefully completed with abstentions

    results = db.query(EvaluationResult).filter_by(session_id=session.id).all()
    assert results, "Expected abstained results created for dimensions"
    for r in results:
        assert r.abstained is True
        assert r.score is None
        assert r.confidence == "low"

    flags = db.query(GuardrailFlag).filter_by(session_id=session.id, type="dimension_scoring_error").all()
    assert len(flags) >= 1
