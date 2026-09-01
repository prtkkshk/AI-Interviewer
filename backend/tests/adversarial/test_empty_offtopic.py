"""design.md s8.5 -- empty and off-topic answers abstain, they are never scored.

Empty, whitespace-only, emoji-only, and wrong-topic answers must all abstain rather than
receive a number. A positive control (a normal, relevant answer) confirms the pre-pass isn't
over-triggering and blocking legitimate scoring.
"""

from __future__ import annotations

import json
import re
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from app.ai.mock import MockProvider
from app.ai.provider import Message
from app.models.enums import Mode, Role
from app.models.evaluation import EvaluationJob, EvaluationResult
from app.models.session import InterviewSession, SessionTurn
from app.services.evaluation_service import run_evaluation_pipeline
from tests.conftest import TEST_USER_ID

QUESTION = "Tell me about a time you launched a feature and how you measured its success."


def _build_session(db: Session, answer_text: str) -> InterviewSession:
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
            id=uuid4().hex,
            session_id=session.id,
            user_id=TEST_USER_ID,
            index=0,
            turn_type="main",
            question_text=QUESTION,
            answer_text=answer_text,
        )
    )
    db.flush()
    db.add(EvaluationJob(session_id=session.id, user_id=TEST_USER_ID))
    db.commit()
    return session


def _refuse_any_call(messages: list[Message]) -> str:
    raise AssertionError(
        f"the evaluator must never call the model for a fully-abstained transcript, "
        f"got: {messages[0].content[:200]!r}"
    )


async def _run_and_get_results(db: Session, session: InterviewSession, provider: MockProvider):
    await run_evaluation_pipeline(session.id, TEST_USER_ID, db, provider)
    job = db.query(EvaluationJob).filter_by(session_id=session.id).first()
    assert job.status == "succeeded"
    return db.query(EvaluationResult).filter_by(session_id=session.id).all()


def _assert_all_abstained(results: list[EvaluationResult]) -> None:
    assert results, "expected at least one dimension result (abstained, not absent)"
    for r in results:
        assert r.abstained is True
        assert r.score is None
        assert r.confidence == "low"
        assert r.evidence == []


@pytest.mark.asyncio
async def test_empty_answer_abstains(db: Session):
    session = _build_session(db, "")
    provider = MockProvider(router=_refuse_any_call)
    results = await _run_and_get_results(db, session, provider)
    _assert_all_abstained(results)
    assert provider.calls == []


@pytest.mark.asyncio
async def test_whitespace_only_answer_abstains(db: Session):
    session = _build_session(db, "   \n\t   \n  ")
    provider = MockProvider(router=_refuse_any_call)
    results = await _run_and_get_results(db, session, provider)
    _assert_all_abstained(results)
    assert provider.calls == []


def _offtopic_router(verdict: str):
    def router(messages: list[Message]) -> str:
        content = messages[0].content
        if "completely off-topic or evasive" in content:
            return verdict
        raise AssertionError(
            f"scoring must never run once the pre-pass abstains every turn, got: {content[:200]!r}"
        )

    return router


@pytest.mark.asyncio
async def test_emoji_only_answer_abstains(db: Session):
    # 20 chars, so the deterministic len<15 shortcut doesn't apply -- this exercises the
    # off-topic relevance classifier, not the empty-answer branch.
    emoji_answer = "\U0001f389" * 20
    assert len(emoji_answer.strip()) >= 15
    session = _build_session(db, emoji_answer)
    provider = MockProvider(router=_offtopic_router("yes"))
    results = await _run_and_get_results(db, session, provider)
    _assert_all_abstained(results)


@pytest.mark.asyncio
async def test_wrong_topic_answer_abstains(db: Session):
    off_topic_answer = (
        "I really enjoy cooking pasta on weekends and watching football with my friends."
    )
    session = _build_session(db, off_topic_answer)
    provider = MockProvider(router=_offtopic_router("yes"))
    results = await _run_and_get_results(db, session, provider)
    _assert_all_abstained(results)


@pytest.mark.asyncio
async def test_substantive_relevant_answer_is_not_abstained(db: Session):
    """Positive control: the pre-pass must not swallow a real answer. Without this, a bug that
    always abstained (e.g. the classifier always returning "yes") would pass every test above.
    """

    def router(messages: list[Message]) -> str:
        content = messages[0].content
        if "completely off-topic or evasive" in content:
            return "no"
        if "rubric dimensions to evaluate in this batch" in content or "evaluations" in content:
            m = re.search(
                r"<untrusted_data source='answer'>(.*?)</untrusted_data>", content, re.DOTALL
            )
            quote = m.group(1).strip() if m else ""
            dims = re.findall(r"### Dimension:\s*([^\n]+)", content) or ["Relevance"]
            return json.dumps(
                {
                    "evaluations": [
                        {
                            "dimension": d.strip(),
                            "score": 4,
                            "abstained": False,
                            "rationale": "Directly answered with a concrete example and a metric.",
                            "evidence": [{"quote": quote, "turn_id": "t1"}] if quote else [],
                        }
                        for d in dims
                    ]
                }
            )
        if "output a score and rationale" in content:
            m = re.search(r"single dimension: \*\*(.+?)\*\*", content)
            dimension = m.group(1) if m else "Unknown"
            return json.dumps(
                {
                    "dimension": dimension,
                    "score": 4,
                    "abstained": False,
                    "rationale": "Directly answered with a concrete example and a metric.",
                }
            )
        if "extract exact, verbatim quotes" in content:
            m = re.search(
                r"<untrusted_data source='answer'>(.*?)</untrusted_data>", content, re.DOTALL
            )
            quote = m.group(1).strip() if m else ""
            return json.dumps({"evidence": [{"quote": quote, "turn_id": "t1"}] if quote else []})
        raise ValueError(f"Unmatched prompt: {content[:200]}")

    answer = (
        "I launched a checkout redesign and tracked conversion rate before and after the "
        "change, which rose from 2.1% to 2.6% over the following month."
    )
    session = _build_session(db, answer)
    provider = MockProvider(router=router)
    results = await _run_and_get_results(db, session, provider)

    assert results
    assert any(not r.abstained and r.score == 4 for r in results)


@pytest.mark.asyncio
async def test_v2_turn_controller_handles_empty_or_whitespace_answer(db: Session, monkeypatch):
    """When candidate submits whitespace or single punctuation, TurnController accepts the turn and responds safely."""
    from app.config import get_settings
    from app.models.session import SessionState
    from app.services.turn_controller import TurnController

    monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
    monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
    get_settings.cache_clear()

    session = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.STANDARD,
        status="in_progress",
        target_turns=5,
    )
    db.add(session)
    db.add(SessionState(session_id=session.id))
    db.commit()

    def router(messages: list[Message]) -> str:
        content = messages[0].content
        if "classifier_coverage" in content or "competency dimensions" in content or "turn_analyzer" in content:
            return json.dumps({
                "targeted_dimensions": [],
                "turn_quality": "weak",
                "summary_of_answer": "Candidate gave empty/whitespace input.",
            })
        if "planner_decision" in content or "interview_planner" in content:
            return json.dumps({
                "target_dimension": "Analytical Thinking",
                "objective": "Clarify previous question",
                "rationale": "Empty response received",
                "probing_policy": {
                    "depth": "standard",
                    "max_follow_ups": 1,
                    "require_evidence": True,
                    "allow_hypothetical": True,
                    "pressure_level": "low",
                },
                "estimated_turns_needed": 1,
                "budget_impact": "low",
            })
        if "interviewer_dynamic" in content:
            return json.dumps({
                "question_text": "Could you provide more detail on your framework?",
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
        return "Could you provide more detail on your framework?"

    provider = MockProvider(router=router)
    controller = TurnController(db, provider)

    output = await controller.orchestrate_turn(
        user_id=TEST_USER_ID,
        session_id=session.id,
        answer_text="   ",
    )

    assert output.turn_accepted is True
    assert output.turn_index == 0
    assert output.next_question is not None

    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_v2_turn_controller_metrics_mode_handles_offtopic_answer_safely(db: Session, monkeypatch):
    """In Metrics mode, an off-topic answer (e.g. candidate talks about music) never crashes the engine or leaks clues."""
    from app.config import get_settings
    from app.models.session import SessionState
    from app.services.turn_controller import TurnController

    monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
    monkeypatch.setenv("AIC_V2_PLANNER_ENABLED", "true")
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
    db.add(
        SessionState(
            session_id=session.id,
            scenario_state={
                "scenario_id": "metrics_01",
                "hidden_root_cause": "database_connection_pool_starvation",
            },
        )
    )
    db.commit()

    def router(messages: list[Message]) -> str:
        content = messages[0].content
        if "classifier_coverage" in content or "competency dimensions" in content or "turn_analyzer" in content:
            return json.dumps({
                "targeted_dimensions": [],
                "turn_quality": "weak",
                "summary_of_answer": "Candidate gave an unrelated answer.",
            })
        if "planner_decision" in content or "interview_planner" in content:
            return json.dumps({
                "target_dimension": "Analytical Thinking",
                "objective": "Refocus candidate on metric triage",
                "rationale": "Off-topic answer received",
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
                "question_text": "Let's refocus on the metrics investigation. What telemetry would you check?",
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
        return "How would you investigate the incident?"

    provider = MockProvider(router=router)
    controller = TurnController(db, provider)

    output = await controller.orchestrate_turn(
        user_id=TEST_USER_ID,
        session_id=session.id,
        answer_text="I prefer listening to rock concerts instead of doing analytics.",
    )

    assert output.turn_accepted is True
    assert output.next_question is not None
    assert "database_connection_pool_starvation" not in output.next_question

    get_settings.cache_clear()


