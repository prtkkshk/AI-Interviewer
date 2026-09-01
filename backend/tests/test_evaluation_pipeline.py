import json

import pytest
from sqlalchemy.orm import Session

from app.ai.evaluator import Evaluator
from app.ai.mock import MockProvider
from app.ai.provider import Message
from app.models.enums import Mode, Role
from app.models.evaluation import EvaluationJob, EvaluationResult, GuardrailFlag
from app.models.session import InterviewSession, SessionTurn
from app.schemas.transcript import PublicTranscript, TranscriptTurn
from app.services.evaluation_service import (
    run_evaluation_pipeline,
    run_evaluation_pipeline_background,
)
from tests.conftest import TEST_USER_ID


@pytest.mark.asyncio
async def test_star_completeness_prompt_actually_carries_the_transcript():
    """Regression test: evaluator_star.md used {{ jinja }} placeholders too, same bug class as
    interviewer_behavioral.md (Prompt.render() is str.format(), which leaves doubled braces as
    literal text). The star-completeness report that's supposed to feed Structure/Specificity
    scoring was being generated from a prompt that never actually contained the transcript.
    """
    captured = {}

    def router(messages):
        captured["content"] = messages[-1].content
        return "The candidate covered Situation and Task but never stated a concrete Result."

    provider = MockProvider(router=router)
    evaluator = Evaluator(provider)

    transcript = PublicTranscript(
        session_id="s1",
        role="pm",
        mode="behavioral",
        target_turns=2,
        turns=[
            TranscriptTurn(
                turn_id="t1",
                index=0,
                turn_type="main",
                question="Tell me about a time you missed a deadline.",
                answer="I missed a deadline once because I underestimated the scope.",
            )
        ],
    )

    await evaluator.evaluate_star_completeness(transcript)

    content = captured["content"]
    assert "{{" not in content and "}}" not in content
    assert "Tell me about a time you missed a deadline." in content
    assert "I missed a deadline once because I underestimated the scope." in content


@pytest.fixture
def mock_session(db: Session) -> InterviewSession:
    sess = InterviewSession(
        id="test_sess_eval",
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.STANDARD,
        status="completed",
        target_turns=2,
    )
    db.add(sess)

    t1 = SessionTurn(
        id="t1",
        session_id=sess.id,
        user_id=TEST_USER_ID,
        index=0,
        turn_type="main",
        question_text="Tell me about a time you launched a feature.",
        answer_text="I launched the beta feature using metrics.",
    )
    t2 = SessionTurn(
        id="t2",
        session_id=sess.id,
        user_id=TEST_USER_ID,
        index=1,
        turn_type="main",
        question_text="How did you measure success?",
        answer_text="I measured it by looking at retention.",
    )
    db.add_all([t1, t2])
    db.flush()

    job = EvaluationJob(session_id=sess.id, user_id=TEST_USER_ID)
    db.add(job)
    db.commit()

    return sess


@pytest.mark.asyncio
async def test_full_pipeline_happy_path(db: Session, mock_session: InterviewSession):
    def route_mock(messages: list[Message]) -> str:
        content = messages[0].content
        if "completely off-topic or evasive" in content:
            return "no"
        elif "rubric dimensions to evaluate in this batch" in content or "evaluations" in content:
            import re

            dims = re.findall(r"### Dimension:\s*([^\n]+)", content)
            if not dims:
                dims = ["Relevance"]
            return json.dumps(
                {
                    "evaluations": [
                        {
                            "dimension": d.strip(),
                            "score": 4,
                            "abstained": False,
                            "rationale": "Good answer.",
                            "evidence": [
                                {
                                    "quote": "I launched the beta feature using metrics.",
                                    "turn_id": "t1",
                                }
                            ],
                        }
                        for d in dims
                    ]
                }
            )
        elif "output a score and rationale" in content:
            return json.dumps(
                {
                    "dimension": "Relevance",
                    "score": 4,
                    "abstained": False,
                    "rationale": "Good answer.",
                }
            )
        elif "extract exact, verbatim quotes" in content:
            return json.dumps(
                {
                    "evidence": [
                        {"quote": "I launched the beta feature using metrics.", "turn_id": "t1"}
                    ]
                }
            )
        raise ValueError(f"Unmatched prompt: {content[:200]}")

    provider = MockProvider(router=route_mock)

    await run_evaluation_pipeline(mock_session.id, mock_session.user_id, db, provider)

    job = db.query(EvaluationJob).filter_by(session_id=mock_session.id).first()
    assert job.status == "succeeded"
    assert job.progress == 100

    results = db.query(EvaluationResult).filter_by(session_id=mock_session.id).all()
    assert len(results) > 0
    # The exact number depends on how many universal/PM dimensions load in test

    # Check that evidence was verified and kept
    assert any(r.score == 4 for r in results)
    assert any(len(r.evidence) > 0 for r in results)

    flags = db.query(GuardrailFlag).filter_by(session_id=mock_session.id).all()
    assert len(flags) == 0


@pytest.mark.asyncio
async def test_fabricated_quote_dropped_and_flagged(db: Session, mock_session: InterviewSession):
    def route_mock(messages: list[Message]) -> str:
        content = messages[0].content
        if "completely off-topic or evasive" in content:
            return "no"
        elif "rubric dimensions to evaluate in this batch" in content or "evaluations" in content:
            import re

            dims = re.findall(r"### Dimension:\s*([^\n]+)", content)
            if not dims:
                dims = ["Structure"]
            return json.dumps(
                {
                    "evaluations": [
                        {
                            "dimension": d.strip(),
                            "score": 5,
                            "abstained": False,
                            "rationale": "Perfect.",
                            "evidence": [{"quote": "I drove 200% growth.", "turn_id": "t1"}],
                        }
                        for d in dims
                    ]
                }
            )
        elif "output a score and rationale" in content:
            return json.dumps(
                {"dimension": "Structure", "score": 5, "abstained": False, "rationale": "Perfect."}
            )
        elif "extract exact, verbatim quotes" in content:
            # Fabricated quote that is not in the transcript
            return json.dumps({"evidence": [{"quote": "I drove 200% growth.", "turn_id": "t1"}]})
        raise ValueError(f"Unmatched prompt: {content[:200]}")

    provider = MockProvider(router=route_mock)

    await run_evaluation_pipeline(mock_session.id, mock_session.user_id, db, provider)

    results = db.query(EvaluationResult).filter_by(session_id=mock_session.id).all()

    # Since all extracted quotes are fabricated, they should be dropped,
    # leaving no verified evidence -> dimension should abstain.
    assert all(r.abstained for r in results)
    assert all(r.score is None for r in results)
    assert all(len(r.evidence) == 0 for r in results)
    assert all(r.confidence == "low" for r in results)

    flags = db.query(GuardrailFlag).filter_by(session_id=mock_session.id).all()
    assert len(flags) > 0
    assert any(f.type == "evidence_unverified" for f in flags)


@pytest.mark.asyncio
async def test_all_abstain_path(db: Session, mock_session: InterviewSession):
    # If the user answered <15 chars, off_topic_classifier is skipped, but we'll mock it
    # We will modify the session's answers to be very short
    for turn in mock_session.turns:
        turn.answer_text = "idk"
    db.commit()

    provider = MockProvider(responses=[])  # shouldn't even be called for scoring if all abstained

    await run_evaluation_pipeline(mock_session.id, mock_session.user_id, db, provider)

    results = db.query(EvaluationResult).filter_by(session_id=mock_session.id).all()
    assert len(results) > 0
    assert all(r.abstained for r in results)
    assert all(r.score is None for r in results)


@pytest.mark.asyncio
async def test_dimension_scoring_error_abstains_instead_of_failing_the_job(
    db: Session, mock_session: InterviewSession
):
    """A totally unreachable LLM must not fail the whole job -- run_evaluation_pipeline wraps
    each dimension's evaluate_dimension call in its own try/except specifically so one bad
    (or entirely absent) model response abstains that dimension honestly instead of taking
    down every already-scoreable dimension with it. This is the same abstain-not-fabricate
    rule as the empty/off-topic pre-pass, just applied per dimension. The job itself still
    "succeeds" -- with every dimension abstained, low confidence, and a GuardrailFlag raised
    per dimension -- rather than surfacing an opaque "failed" state with no diagnostic detail.
    """

    class ExplodingProvider(MockProvider):
        async def chat(self, *args, **kwargs):
            raise ValueError("LLM died")

    provider = ExplodingProvider()

    await run_evaluation_pipeline(mock_session.id, mock_session.user_id, db, provider)

    job = db.query(EvaluationJob).filter_by(session_id=mock_session.id).first()
    assert job.status == "succeeded"
    assert job.error is None

    results = db.query(EvaluationResult).filter_by(session_id=mock_session.id).all()
    assert len(results) > 0
    assert all(r.abstained for r in results)
    assert all(r.score is None for r in results)
    assert all(r.confidence == "low" for r in results)

    flags = db.query(GuardrailFlag).filter_by(session_id=mock_session.id).all()
    assert any(f.type == "dimension_scoring_error" for f in flags)


@pytest.mark.asyncio
async def test_session_not_found_fails_the_job(db: Session, mock_session: InterviewSession):
    """The outer try/except still exists for failures that are NOT a single dimension's LLM
    call -- e.g. the interview lookup (scoped to session_id + user_id) coming up empty even
    though the EvaluationJob row was found. That is the one path that should still mark the
    job "failed" outright, since there is no per-dimension result to honestly abstain into.

    We can't reproduce this by deleting the InterviewSession row: evaluation_jobs.session_id
    is ON DELETE CASCADE, so the DB (foreign_keys=ON, see app/db.py) deletes the EvaluationJob
    right along with it, and the pipeline would return early at the "job not found" guard
    instead of ever reaching the branch under test. Instead we reproduce the actual shape of
    the bug this guards against: a job whose user_id doesn't match the session's real owner
    (e.g. a stale/incorrect user_id reaching the pipeline) -- the job lookup (by session_id +
    that user_id) still finds the job, but the interview lookup (by session_id + that same
    user_id) legitimately finds nothing.
    """
    from tests.conftest import OTHER_USER_ID

    job = db.query(EvaluationJob).filter_by(session_id=mock_session.id).first()
    job.user_id = OTHER_USER_ID
    db.commit()

    provider = MockProvider(responses=[])

    await run_evaluation_pipeline(mock_session.id, OTHER_USER_ID, db, provider)

    job = (
        db.query(EvaluationJob).filter_by(session_id=mock_session.id, user_id=OTHER_USER_ID).first()
    )
    assert job.status == "failed"
    assert job.error == "Session not found"


@pytest.mark.asyncio
async def test_run_evaluation_pipeline_background_manages_own_session(db: Session, mock_session: InterviewSession):
    """Regression test: background evaluation tasks must create and close their own DB session,
    releasing read transactions so concurrent operations never trigger SQLite 'database is locked'.
    """
    def route_mock(messages: list[Message]) -> str:
        content = messages[0].content
        if "classifier_off_topic" in content or "off-topic" in content.lower():
            return json.dumps({"is_off_topic": False, "reason": ""})
        if "Dimensions to score (universal batch):" in content or "batch" in content.lower():
            return json.dumps({
                "evaluations": [
                    {
                        "dimension": "Communication",
                        "score": 4.0,
                        "abstained": False,
                        "rationale": "Clear and structured.",
                        "evidence": [{"quote": "I launched the beta feature using metrics.", "turn_id": "t1"}],
                    }
                ]
            })
        return json.dumps({
            "evaluations": [
                {
                    "dimension": "Product Sense",
                    "score": 4.0,
                    "abstained": False,
                    "rationale": "Good focus.",
                    "evidence": [{"quote": "I measured it by looking at retention.", "turn_id": "t2"}],
                }
            ]
        })

    provider = MockProvider(router=route_mock)
    from app.db import get_db
    from app.main import app

    app.dependency_overrides[get_db] = lambda: db
    try:
        await run_evaluation_pipeline_background(
            mock_session.id, mock_session.user_id, provider=provider
        )

        job = db.query(EvaluationJob).filter_by(session_id=mock_session.id).first()
        assert job is not None
        assert job.status == "succeeded"
        assert job.progress == 100
        results = db.query(EvaluationResult).filter_by(session_id=mock_session.id).all()
        assert len(results) > 0
    finally:
        app.dependency_overrides.pop(get_db, None)


