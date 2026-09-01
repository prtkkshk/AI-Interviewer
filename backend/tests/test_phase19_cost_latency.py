"""Tests for Phase 19: Cost & Latency Guardrails in Production.

Covers:
1. Session-level running cost cap triggering graceful early-close with GuardrailFlag(cost_cap_reached).
2. Rolling summarization under long session load confirming prompt token counts plateau non-linearly.
3. Mid-session outage simulation (LLMUnavailable / 503) and clean resume-after-recovery.
"""

from __future__ import annotations

import json
import random
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.ai.mock import MockProvider
from app.ai.provider import Message
from app.config import get_settings
from app.db import Base
from app.errors import LLMUnavailable
from app.models.enums import Mode, Role, SessionStatus
from app.models.evaluation import GuardrailFlag
from app.models.session import InterviewSession
from app.models.user import User
from app.routers.sessions import _guardrail_copy
from app.services.corpus_service import sync_corpus_to_db
from app.services.question_service import load_seed_bank
from app.services.scenario_service import load_scenarios
from app.services.session_service import create_session, submit_answer


@pytest.fixture(autouse=True)
def clean_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def generate_mock_embeddings(texts: list[str], **kwargs) -> list[list[float]]:
    res = []
    for t in texts:
        rng = random.Random(t)
        res.append([rng.gauss(0.0, 1.0) for _ in range(32)])
    return res


def build_test_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    db.add(User(id="test-p19-user", email="p19@example.com", display_name="P19 Test"))
    load_seed_bank(db)
    load_scenarios(db)
    try:
        sync_corpus_to_db(db)
    except Exception:
        pass
    db.commit()
    return db


@pytest.mark.asyncio
async def test_cost_cap_graceful_early_close():
    """Session exceeding configured cost ceiling must close gracefully with GuardrailFlag."""
    db = build_test_db()
    settings = get_settings()
    original_cap = settings.session_cost_cap_usd

    try:
        # Configure a tight ceiling of $0.05
        settings.session_cost_cap_usd = 0.05

        def router(messages: list[Message]) -> str:
            content = messages[0].content
            if "classifier_coverage" in content or "competency dimensions" in content:
                return json.dumps(
                    {
                        "targeted_dimensions": [
                            {
                                "dimension_id": "Tradeoff Awareness",
                                "assessed_quality": "strong",
                                "evidence_snippet": "balancing latency vs accuracy",
                                "confidence": 1.0,
                                "reasoning": "Considered tradeoffs.",
                            }
                        ],
                        "turn_quality": "strong",
                        "summary_of_answer": "Discussed tradeoffs.",
                    }
                )
            if "interviewer_critic" in content or "critic" in content:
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
                        "question_text": "How would you monitor this metric in production?",
                        "move": "probe_assumption",
                        "targets_dimension": "Technical Depth",
                    }
                )
            return "Tell me about your approach."

        provider = MockProvider(router=router)
        provider.embed = AsyncMock(side_effect=generate_mock_embeddings)

        session = await create_session(
            db=db,
            provider=provider,
            user_id="test-p19-user",
            role=Role.PM,
            mode=Mode.STANDARD,
            target_turns=8,
        )

        assert session.status == SessionStatus.IN_PROGRESS

        # Simulate prior turns accumulating cost above ceiling ($0.06 > $0.05)
        session.total_cost_usd = 0.06
        db.commit()

        # Candidate submits answer to open question
        res = await submit_answer(
            db=db,
            provider=provider,
            session_id=session.id,
            user_id="test-p19-user",
            answer_text="I would optimize for low latency by balancing latency vs accuracy.",
        )

        # Session should conclude gracefully (finished=True), not crash or continue
        assert res.finished is True
        assert res.turn is None

        # Verify DB session state
        db_session = db.get(InterviewSession, session.id)
        assert db_session.status == SessionStatus.COMPLETED

        # Verify GuardrailFlag(type="cost_cap_reached", shown_to_user=True)
        flags = (
            db.query(GuardrailFlag).filter_by(session_id=session.id, type="cost_cap_reached").all()
        )
        assert len(flags) == 1
        flag = flags[0]
        assert flag.severity == "warn"
        assert flag.shown_to_user is True
        assert flag.detail["total_cost_usd"] == 0.06
        assert flag.detail["cost_cap_usd"] == 0.05

        # Verify candidate-facing wording
        msg, adv = _guardrail_copy(flag.type, flag.detail)
        assert "resource limit" in msg.lower() or "cost ceiling" in msg.lower()
        assert len(adv) > 0

    finally:
        settings.session_cost_cap_usd = original_cap


@pytest.mark.asyncio
async def test_rolling_summarization_token_count_plateau(monkeypatch):
    """Test that token counts sent to the model plateau with rolling summarization under long session load."""
    monkeypatch.setenv("AIC_MODEL_PROFILE", "openai-fast")
    from app.config import get_settings

    get_settings.cache_clear()

    db = build_test_db()
    recorded_prompt_lengths: list[int] = []

    def router(messages: list[Message]) -> str:
        content = messages[0].content
        content_lower = content.lower()
        if "critic and quality validator" in content_lower:
            return json.dumps(
                {
                    "on_topic": True,
                    "repeats_prior_question": False,
                    "leaks_hidden_scenario_info": False,
                    "appropriate_difficulty": True,
                    "demeaning_or_unfair": False,
                    "objection": "",
                    "verdict": "pass",
                }
            )
        if "you are an expert ai interview coach" in content_lower:
            # Record length of rendered prompt string sent to generator
            recorded_prompt_lengths.append(len(content))
            return json.dumps(
                {
                    "question_text": f"Generated follow-up turn {len(recorded_prompt_lengths)} on execution and metrics.",
                    "move": "probe_assumption",
                    "targets_dimension": "Execution Strategy",
                    "rationale": "Probes execution strategy.",
                }
            )
        if "classify the candidate's last answer" in content_lower:
            return json.dumps(
                {
                    "targeted_dimensions": [
                        {
                            "dimension_id": "Execution Strategy",
                            "assessed_quality": "strong",
                            "evidence_snippet": "tracking engagement and retention",
                            "confidence": 1.0,
                            "reasoning": "Selected metrics.",
                        }
                    ],
                    "turn_quality": "strong",
                    "summary_of_answer": "Candidate selected primary metrics.",
                }
            )
        if "dense 2-4 sentence" in content_lower or "classifier_summarize" in content_lower:
            return json.dumps(
                {
                    "summary": "Candidate discussed onboarding metrics, precision vs recall tradeoffs, and guardrail tracking."
                }
            )
        return "Please elaborate."

    provider = MockProvider(router=router)
    provider.embed = AsyncMock(side_effect=generate_mock_embeddings)

    session = await create_session(
        db=db,
        provider=provider,
        user_id="test-p19-user",
        role=Role.PM,
        mode=Mode.STANDARD,
        target_turns=8,
    )

    # Substantial PM answers (~600 chars each) across 6 turns to exceed the 800-token budget
    long_answer = (
        "In this scenario, I would define primary North Star metrics around active daily engagement and user retention. "
        "Specifically, I would measure conversion rates at each onboarding funnel stage from landing page to first value realization. "
        "For the recommendation engine, I would track precision and recall along with click-through rate on suggested items. "
        "Finally, I would establish critical guardrail metrics on customer churn, p99 API latency, data privacy compliance, "
        "and operational infrastructure cost to ensure that growth is sustainable and does not degrade overall platform reliability."
    )

    for turn_idx in range(6):
        res = await submit_answer(
            db=db,
            provider=provider,
            session_id=session.id,
            user_id="test-p19-user",
            answer_text=f"{long_answer} (Turn {turn_idx + 1} architectural deep dive and stakeholder alignment).",
        )
        if res.finished:
            break

    # We should have multiple recorded interviewer_dynamic prompts
    assert len(recorded_prompt_lengths) >= 4

    # Check token growth behavior: the prompt length should plateau (bounded)
    # The difference between later turns (e.g. prompt 4 and prompt 5) should be much smaller
    # than if all past 6 turns were linearly appended.
    last_len = recorded_prompt_lengths[-1]
    second_to_last_len = recorded_prompt_lengths[-2]

    # Difference between consecutive later turns must be bounded (< 400 chars vs > 1000 without summarization)
    late_turn_growth = abs(last_len - second_to_last_len)
    assert late_turn_growth < 400, f"Token growth did not plateau: {recorded_prompt_lengths}"


@pytest.mark.asyncio
async def test_outage_mid_session_and_resume_after_recovery(monkeypatch):
    """Simulated outage mid-session raises LLMUnavailable; session resumes cleanly on recovery."""
    monkeypatch.setenv("AIC_MODEL_PROFILE", "openai-fast")
    from app.config import get_settings

    get_settings.cache_clear()

    db = build_test_db()
    is_outage = True

    def router(messages: list[Message]) -> str:
        nonlocal is_outage
        content = messages[0].content
        content_lower = content.lower()
        if is_outage:
            raise LLMUnavailable("API 503 Service Unavailable (Simulated Outage)")

        if "critic and quality validator" in content_lower:
            return json.dumps(
                {
                    "on_topic": True,
                    "repeats_prior_question": False,
                    "leaks_hidden_scenario_info": False,
                    "appropriate_difficulty": True,
                    "demeaning_or_unfair": False,
                    "objection": "",
                    "verdict": "pass",
                }
            )
        if "classify the candidate's last answer" in content_lower:
            return json.dumps(
                {
                    "targeted_dimensions": [
                        {
                            "dimension_id": "Structure",
                            "assessed_quality": "strong",
                            "evidence_snippet": "structured framework",
                            "confidence": 1.0,
                            "reasoning": "Followed clear structure.",
                        }
                    ],
                    "turn_quality": "strong",
                    "summary_of_answer": "Used structured framework.",
                }
            )
        if "you are an expert ai interview coach" in content_lower:
            return json.dumps(
                {
                    "question_text": "What risks would you anticipate during rollout?",
                    "move": "inject_constraint",
                    "targets_dimension": "Execution Strategy",
                    "rationale": "Probes execution risk.",
                }
            )
        return "Can you elaborate?"

    provider = MockProvider(router=router)
    provider.embed = AsyncMock(side_effect=generate_mock_embeddings)

    # Initial session creation without outage
    is_outage = False
    session = await create_session(
        db=db,
        provider=provider,
        user_id="test-p19-user",
        role=Role.PM,
        mode=Mode.STANDARD,
        target_turns=5,
    )
    assert len(session.turns) == 1
    t1_id = session.turns[0].id

    # Substantial answer (> 45 words) to avoid triggering thin-answer follow-up
    candidate_answer = (
        "I approach this problem with a structured framework where I first clarify customer personas and core user needs, "
        "then analyze friction points across the full onboarding funnel, and finally prioritize high-impact solutions "
        "using a reach-impact-confidence-effort prioritization matrix to balance immediate user acquisition with long-term retention and engagement metrics."
    )

    # Simulate outage starting before submitting turn 1
    is_outage = True
    with pytest.raises(LLMUnavailable) as exc_info:
        await submit_answer(
            db=db,
            provider=provider,
            session_id=session.id,
            user_id="test-p19-user",
            answer_text=candidate_answer,
        )
    assert "503" in str(exc_info.value) or "Unavailable" in str(exc_info.value)

    # In FastAPI request lifecycle, unhandled exception rolls back transaction
    db.rollback()

    # Verify session remains in progress and ready to retry
    session_after_outage = db.get(InterviewSession, session.id)
    assert session_after_outage.status == SessionStatus.IN_PROGRESS
    open_turn = next((t for t in session_after_outage.turns if t.answer_text is None), None)
    assert open_turn is not None
    assert open_turn.id == t1_id

    # Outage resolves
    is_outage = False

    # Candidate reloads and submits turn 1
    res = await submit_answer(
        db=db,
        provider=provider,
        session_id=session.id,
        user_id="test-p19-user",
        answer_text=candidate_answer,
    )
    assert res.session.status == SessionStatus.IN_PROGRESS
    assert len(res.session.turns) == 2
    assert res.turn is not None
    assert res.turn.question_text == "What risks would you anticipate during rollout?"
