"""design.md s8.1 -- contradiction detection.

A resume metric claim the candidate's own answer can't back up must raise
GuardrailFlag(type=contradiction, severity=info, shown_to_user=True) -- and must NEVER move a
score. Contradiction is "worth being ready for", not a deduction (design.md s8.1, PRD s8).
"""

from __future__ import annotations

import json
import re
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from app.ai.evaluator import Evaluator, find_discussing_turn, run_contradiction_pass
from app.ai.mock import MockProvider
from app.ai.provider import Message
from app.models.enums import Mode, Role
from app.models.evaluation import EvaluationJob, EvaluationResult, GuardrailFlag
from app.models.session import InterviewSession, SessionTurn
from app.schemas.transcript import PublicTranscript, TranscriptTurn
from app.services.evaluation_service import run_evaluation_pipeline
from tests.conftest import TEST_USER_ID

PROFILE = {
    "role_target": "APM",
    "resume_evidence": [
        {
            "id": "re_1",
            "claim": "Led the onboarding redesign that boosted activation",
            "kind": "project",
            "period": "2024",
            "metrics": [{"name": "activation", "delta": "+40%"}],
        }
    ],
    "jd_emphasis": [],
    "skills": [],
    "notes": "",
}

DISCUSSED_ANSWER_VAGUE = (
    "I worked on the onboarding flow with my team, but I'm honestly not sure exactly how "
    "activation moved after we shipped it."
)
DISCUSSED_ANSWER_SUPPORTED = (
    "We redesigned onboarding, ran a two-week A/B test against the old flow, and saw a 40% "
    "jump in day-1 activation in the treatment group tied directly to the new flow."
)
UNRELATED_ANSWER = "I mostly worked on vendor contracts and pricing negotiations that quarter."


# --- Pure unit tests: find_discussing_turn + run_contradiction_pass, no DB, no pipeline ---


def _transcript(answer: str) -> PublicTranscript:
    return PublicTranscript(
        session_id="s1",
        role="pm",
        mode="standard",
        target_turns=1,
        candidate_profile=PROFILE,
        turns=[
            TranscriptTurn(
                turn_id="t1",
                index=0,
                turn_type="main",
                question="Tell me about the onboarding redesign and its activation impact.",
                answer=answer,
            )
        ],
    )


def test_find_discussing_turn_matches_on_keyword_overlap():
    transcript = _transcript(DISCUSSED_ANSWER_VAGUE)
    turn = find_discussing_turn(
        "Led the onboarding redesign that boosted activation", "activation", transcript
    )
    assert turn is not None
    assert turn.turn_id == "t1"


def test_find_discussing_turn_returns_none_when_never_discussed():
    transcript = _transcript(UNRELATED_ANSWER)
    turn = find_discussing_turn(
        "Led the onboarding redesign that boosted activation", "activation", transcript
    )
    assert turn is None


@pytest.mark.asyncio
async def test_contradiction_pass_flags_unsupported_claim():
    def router(messages: list[Message]) -> str:
        return json.dumps(
            {
                "supported": False,
                "reason": "Candidate could not explain how the 40% figure was measured.",
                "quote": "I'm honestly not sure exactly how activation moved",
            }
        )

    evaluator = Evaluator(MockProvider(router=router))
    hits = await run_contradiction_pass(evaluator, _transcript(DISCUSSED_ANSWER_VAGUE))

    assert len(hits) == 1
    assert hits[0]["turn_id"] == "t1"
    assert hits[0]["claim"] == "Led the onboarding redesign that boosted activation"
    assert "activation" in hits[0]["metric"]
    assert hits[0]["reason"]


@pytest.mark.asyncio
async def test_contradiction_pass_does_not_flag_supported_claim():
    def router(messages: list[Message]) -> str:
        return json.dumps(
            {
                "supported": True,
                "reason": "Candidate explained the A/B test methodology behind the figure.",
                "quote": "ran a two-week A/B test",
            }
        )

    evaluator = Evaluator(MockProvider(router=router))
    hits = await run_contradiction_pass(evaluator, _transcript(DISCUSSED_ANSWER_SUPPORTED))

    assert hits == []


@pytest.mark.asyncio
async def test_contradiction_pass_skips_claims_never_discussed():
    """No answer touches the claim at all -- nothing to check, and no LLM call made for it."""
    calls = []

    def router(messages: list[Message]) -> str:
        calls.append(messages[0].content)
        return json.dumps({"supported": True, "reason": "n/a", "quote": ""})

    evaluator = Evaluator(MockProvider(router=router))
    hits = await run_contradiction_pass(evaluator, _transcript(UNRELATED_ANSWER))

    assert hits == []
    assert calls == []


# --- Pipeline-level tests: full run_evaluation_pipeline, DB-backed ---


def _build_session(db: Session, answer: str) -> InterviewSession:
    session = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.STANDARD,
        status="completed",
        target_turns=1,
        profile_snapshot=PROFILE,
    )
    turn_id = uuid4().hex
    db.add(session)
    db.add(
        SessionTurn(
            id=turn_id,
            session_id=session.id,
            user_id=TEST_USER_ID,
            index=0,
            turn_type="main",
            question_text="Tell me about the onboarding redesign and its activation impact.",
            answer_text=answer,
        )
    )
    db.flush()
    db.add(EvaluationJob(session_id=session.id, user_id=TEST_USER_ID))
    db.commit()
    return session


def _pipeline_router(fixed_score: int, supported: bool, quote: str):
    def router(messages: list[Message]) -> str:
        content = messages[0].content
        if "completely off-topic or evasive" in content:
            return "no"
        if "actually supports one specific metric" in content:
            return json.dumps(
                {
                    "supported": supported,
                    "reason": "Deterministic mock verdict for this test.",
                    "quote": quote,
                }
            )
        if "rubric dimensions to evaluate in this batch" in content or "evaluations" in content:
            m = re.search(r"\[id: (\S+)\]", content)
            turn_id = m.group(1) if m else "t1"
            dims = re.findall(r"### Dimension:\s*([^\n]+)", content) or ["Relevance"]
            return json.dumps(
                {
                    "evaluations": [
                        {
                            "dimension": d.strip(),
                            "score": fixed_score,
                            "abstained": False,
                            "rationale": "Scored strictly against the rubric anchors.",
                            "evidence": [{"quote": quote, "turn_id": turn_id}],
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
                    "score": fixed_score,
                    "abstained": False,
                    "rationale": "Scored strictly against the rubric anchors.",
                }
            )
        if "extract exact, verbatim quotes" in content:
            m = re.search(r"\[id: (\S+)\]", content)
            turn_id = m.group(1) if m else "t1"
            return json.dumps({"evidence": [{"quote": quote, "turn_id": turn_id}]})
        raise ValueError(f"Unmatched prompt: {content[:200]}")

    return router


@pytest.mark.asyncio
async def test_unsupported_claim_raises_flag_with_no_score_penalty(db: Session):
    session = _build_session(db, DISCUSSED_ANSWER_VAGUE)
    provider = MockProvider(
        router=_pipeline_router(fixed_score=4, supported=False, quote=DISCUSSED_ANSWER_VAGUE)
    )

    await run_evaluation_pipeline(session.id, TEST_USER_ID, db, provider)

    job = db.query(EvaluationJob).filter_by(session_id=session.id).first()
    assert job.status == "succeeded"

    results = db.query(EvaluationResult).filter_by(session_id=session.id).all()
    assert results
    for r in results:
        assert not r.abstained
        assert r.score == 4, "the contradiction outcome must never change a dimension's score"

    flags = db.query(GuardrailFlag).filter_by(session_id=session.id, type="contradiction").all()
    assert len(flags) == 1
    flag = flags[0]
    assert flag.severity == "info"
    assert flag.shown_to_user is True
    assert flag.detail["claim"] == "Led the onboarding redesign that boosted activation"
    assert "activation" in flag.detail["metric"]


@pytest.mark.asyncio
async def test_supported_claim_raises_no_contradiction_flag(db: Session):
    session = _build_session(db, DISCUSSED_ANSWER_SUPPORTED)
    provider = MockProvider(
        router=_pipeline_router(fixed_score=4, supported=True, quote=DISCUSSED_ANSWER_SUPPORTED)
    )

    await run_evaluation_pipeline(session.id, TEST_USER_ID, db, provider)

    results = db.query(EvaluationResult).filter_by(session_id=session.id).all()
    for r in results:
        assert r.score == 4

    flags = db.query(GuardrailFlag).filter_by(session_id=session.id, type="contradiction").all()
    assert flags == []


@pytest.mark.asyncio
async def test_claim_never_discussed_raises_no_flag_in_pipeline(db: Session):
    session = _build_session(db, UNRELATED_ANSWER)
    provider = MockProvider(
        router=_pipeline_router(fixed_score=4, supported=False, quote=UNRELATED_ANSWER)
    )

    await run_evaluation_pipeline(session.id, TEST_USER_ID, db, provider)

    flags = db.query(GuardrailFlag).filter_by(session_id=session.id, type="contradiction").all()
    assert flags == []


@pytest.mark.asyncio
async def test_unsupported_and_supported_runs_yield_identical_scores(db: Session):
    """Same session content, only the contradiction verdict differs -- scores must be identical
    either way. This is the strongest form of "no score penalty": not just "score is still
    high", but bit-for-bit the same regardless of the guardrail outcome.
    """
    session_a = _build_session(db, DISCUSSED_ANSWER_VAGUE)
    provider_a = MockProvider(
        router=_pipeline_router(fixed_score=3, supported=False, quote=DISCUSSED_ANSWER_VAGUE)
    )
    await run_evaluation_pipeline(session_a.id, TEST_USER_ID, db, provider_a)
    scores_a = sorted(
        r.score for r in db.query(EvaluationResult).filter_by(session_id=session_a.id).all()
    )

    session_b = _build_session(db, DISCUSSED_ANSWER_VAGUE)
    provider_b = MockProvider(
        router=_pipeline_router(fixed_score=3, supported=True, quote=DISCUSSED_ANSWER_VAGUE)
    )
    await run_evaluation_pipeline(session_b.id, TEST_USER_ID, db, provider_b)
    scores_b = sorted(
        r.score for r in db.query(EvaluationResult).filter_by(session_id=session_b.id).all()
    )

    assert scores_a == scores_b


@pytest.mark.asyncio
async def test_multi_claim_contradiction_flags_only_unsupported_claim(db: Session):
    """Session with two resume metric claims: one supported, one contradicted.
    Only the unsupported claim is flagged, and the score remains unpenalized.
    """
    profile = {
        "role_target": "APM",
        "resume_evidence": [
            {
                "id": "re_1",
                "claim": "Led the onboarding redesign that boosted activation",
                "kind": "project",
                "period": "2024",
                "metrics": [{"name": "activation", "delta": "+40%"}],
            },
            {
                "id": "re_2",
                "claim": "Optimized checkout latency and decreased dropoff",
                "kind": "project",
                "period": "2024",
                "metrics": [{"name": "dropoff", "delta": "-15%"}],
            },
        ],
        "jd_emphasis": [],
        "skills": [],
        "notes": "",
    }

    session = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.STANDARD,
        status="completed",
        target_turns=2,
        profile_snapshot=profile,
    )
    db.add(session)
    db.add(
        SessionTurn(
            id="t1",
            session_id=session.id,
            user_id=TEST_USER_ID,
            index=0,
            turn_type="main",
            question_text="How did you improve activation?",
            answer_text="I am not sure how activation changed, I just pushed code.",
        )
    )
    db.add(
        SessionTurn(
            id="t2",
            session_id=session.id,
            user_id=TEST_USER_ID,
            index=1,
            turn_type="main",
            question_text="How did you decrease dropoff?",
            answer_text="We profiled network waterfalls and shaved 200ms off checkout latency, driving a 15% dropoff reduction.",
        )
    )
    db.flush()
    db.add(EvaluationJob(session_id=session.id, user_id=TEST_USER_ID))
    db.commit()

    def router(messages: list[Message]) -> str:
        content = messages[0].content
        if "completely off-topic or evasive" in content:
            return "no"
        if "actually supports one specific metric" in content:
            if "activation" in content:
                return json.dumps({
                    "supported": False,
                    "reason": "Candidate could not explain the activation number.",
                    "quote": "I am not sure how activation changed",
                })
            else:
                return json.dumps({
                    "supported": True,
                    "reason": "Candidate explained the network profiling and latency reduction.",
                    "quote": "shaved 200ms off checkout latency",
                })
        if "rubric dimensions to evaluate in this batch" in content or "evaluations" in content:
            return json.dumps({
                "evaluations": [
                    {
                        "dimension": "Execution",
                        "score": 4,
                        "abstained": False,
                        "rationale": "Solid technical execution on dropoff reduction.",
                        "evidence": [{"quote": "profiled network waterfalls", "turn_id": "t2"}],
                    }
                ]
            })
        if "extract exact, verbatim quotes" in content:
            return json.dumps({"evidence": [{"quote": "profiled network waterfalls", "turn_id": "t2"}]})
        raise ValueError(f"Unmatched: {content[:100]}")

    provider = MockProvider(router=router)
    await run_evaluation_pipeline(session.id, TEST_USER_ID, db, provider)

    flags = db.query(GuardrailFlag).filter_by(session_id=session.id, type="contradiction").all()
    assert len(flags) == 1
    assert "activation" in flags[0].detail["metric"]
    assert flags[0].shown_to_user is True


@pytest.mark.asyncio
async def test_contradiction_pass_llm_failure_does_not_abort_evaluation_job(db: Session):
    """If the LLM raises an error during the contradiction check pass, the evaluation job still succeeds."""
    session = _build_session(db, DISCUSSED_ANSWER_VAGUE)
    base_router = _pipeline_router(fixed_score=3, supported=False, quote=DISCUSSED_ANSWER_VAGUE)

    def router_with_contradiction_failure(messages: list[Message]) -> str:
        content = messages[0].content
        if "actually supports one specific metric" in content:
            raise ValueError("Contradiction model failed to parse prompt")
        return base_router(messages)

    provider = MockProvider(router=router_with_contradiction_failure)
    await run_evaluation_pipeline(session.id, TEST_USER_ID, db, provider)

    job = db.query(EvaluationJob).filter_by(session_id=session.id).first()
    assert job.status == "succeeded"

    results = db.query(EvaluationResult).filter_by(session_id=session.id).all()
    assert results
    assert any(r.score == 3 for r in results)


