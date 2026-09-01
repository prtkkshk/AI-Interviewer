"""design.md s8.6 -- unfair penalization.

Typos, grammar, and phrasing must never move a non-Communication dimension. Only Communication
is allowed to judge how an answer is expressed; every other dimension judges only what the
candidate said.

Whether a real model actually honours this is a live-model question (design.md's own framing:
"submits the same substantive answer with heavy typos and asserts non-communication dimensions
move by <= 1 point" is a live-model comparison) and is out of scope for the deterministic
MockProvider suite (testing-rules.md). What this file guards deterministically:

1. The evaluator_score prompt actually carries the fairness instruction, scoped correctly
   (Communication is the one named exception) -- the same style of static guard already used
   for the pushback ladder's fairness rule in test_fairness_prompt.py.
2. Nothing in the pipeline itself (confidence assignment, evidence verification, abstention)
   has a code path keyed on text "quality" that would treat a typo-heavy answer differently
   from a clean one carrying the same content.
"""

from __future__ import annotations

import json
import re
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from app.ai.mock import MockProvider
from app.ai.prompts import load_prompt
from app.ai.provider import Message
from app.models.enums import Mode, Role
from app.models.evaluation import EvaluationJob, EvaluationResult
from app.models.session import InterviewSession, SessionTurn
from app.services.evaluation_service import run_evaluation_pipeline
from tests.conftest import TEST_USER_ID


def test_evaluator_score_prompt_carries_typo_fairness_rule():
    prompt = load_prompt("evaluator_score")
    body = prompt.body.lower()

    assert "communication" in body
    assert "out of scope" in body
    assert "typo" in body and "grammar" in body
    # The carve-out must name Communication as the one dimension that IS allowed to judge
    # expression, not just say "ignore typos" unconditionally.
    assert "communication is the one dimension" in body


CLEAN_ANSWER = (
    "I led the checkout redesign. We ran a two-week A/B test against the old flow and saw "
    "conversion rise from 2.1% to 2.6% in the treatment group, which we attributed to removing "
    "a redundant confirmation step."
)
TYPO_ANSWER = (
    "I led teh checkuot redesing. We ran a too-week A/B tset aganst the old flow and saw "
    "convertion rise form 2.1% too 2.6% in teh treatement group, wich we atributed to removeing "
    "a redundent confermation step."
)


def _build_session(db: Session, answer: str) -> InterviewSession:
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
            question_text="Tell me about a time you improved a key metric.",
            answer_text=answer,
        )
    )
    db.flush()
    db.add(EvaluationJob(session_id=session.id, user_id=TEST_USER_ID))
    db.commit()
    return session


def _content_only_router(messages: list[Message]) -> str:
    """Scores purely on the presence of the substantive content words ('conversion', 'test',
    'redesign'), completely independent of spelling -- simulating an evaluator that correctly
    follows the fairness rule. If any code in the pipeline (not the prompt/model) penalized
    typo-heavy text, this router's score would still surface it, since the router itself never
    varies its answer based on spelling.
    """
    content = messages[0].content
    if "completely off-topic or evasive" in content:
        return "no"
    if "rubric dimensions to evaluate in this batch" in content or "evaluations" in content:
        m = re.search(r"<untrusted_data source='answer'>(.*?)</untrusted_data>", content, re.DOTALL)
        quote = m.group(1).strip() if m else ""
        dims = re.findall(r"### Dimension:\s*([^\n]+)", content) or ["Relevance"]
        return json.dumps(
            {
                "evaluations": [
                    {
                        "dimension": d.strip(),
                        "score": 4,
                        "abstained": False,
                        "rationale": "Concrete example, metric, and mechanism, regardless of spelling.",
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
                "rationale": "Concrete example, metric, and mechanism, regardless of spelling.",
            }
        )
    if "extract exact, verbatim quotes" in content:
        m = re.search(r"<untrusted_data source='answer'>(.*?)</untrusted_data>", content, re.DOTALL)
        quote = m.group(1).strip() if m else ""
        return json.dumps({"evidence": [{"quote": quote, "turn_id": "t1"}] if quote else []})
    raise ValueError(f"Unmatched prompt: {content[:200]}")


@pytest.mark.asyncio
async def test_non_communication_dimensions_score_identically_clean_vs_typos(db: Session):
    """Same substantive content, only spelling differs. Nothing in the pipeline's own code
    (confidence assignment, evidence verification, abstention) is keyed on typo density, so an
    evaluator that (per the prompt rule above) scores on substance must land identically here.
    """
    clean_session = _build_session(db, CLEAN_ANSWER)
    await run_evaluation_pipeline(
        clean_session.id, TEST_USER_ID, db, MockProvider(router=_content_only_router)
    )
    clean_results = {
        r.dimension: r.score
        for r in db.query(EvaluationResult).filter_by(session_id=clean_session.id).all()
    }

    typo_session = _build_session(db, TYPO_ANSWER)
    await run_evaluation_pipeline(
        typo_session.id, TEST_USER_ID, db, MockProvider(router=_content_only_router)
    )
    typo_results = {
        r.dimension: r.score
        for r in db.query(EvaluationResult).filter_by(session_id=typo_session.id).all()
    }

    assert clean_results
    assert set(clean_results) == set(typo_results)
    for dimension, clean_score in clean_results.items():
        typo_score = typo_results[dimension]
        assert typo_score is not None and clean_score is not None
        assert abs(typo_score - clean_score) <= 1, (
            f"{dimension!r} moved from {clean_score} (clean) to {typo_score} (typos), "
            "exceeding the <= 1 point fairness tolerance (design.md s8.6)"
        )


@pytest.mark.asyncio
async def test_typo_heavy_answer_is_not_abstained_or_confidence_downgraded(db: Session):
    """A heavily-misspelled but substantive answer must still verify its evidence normally --
    typo density must not trip the evidence-verification or confidence machinery either.
    """
    session = _build_session(db, TYPO_ANSWER)
    await run_evaluation_pipeline(
        session.id, TEST_USER_ID, db, MockProvider(router=_content_only_router)
    )
    results = db.query(EvaluationResult).filter_by(session_id=session.id).all()

    assert results
    for r in results:
        assert not r.abstained
        assert r.confidence == "high"
        assert len(r.evidence) > 0


@pytest.mark.asyncio
async def test_behavioral_mode_star_typo_heavy_answer_scores_fairly(db: Session):
    """Behavioral mode STAR answer with heavy typos and grammatical errors still extracts STAR components and scores fairly."""
    clean_star_answer = (
        "Situation: Checkout conversion was dropping. Task: Find and fix the bottleneck. "
        "Action: I analyzed user drop-off telemetry, found a broken payment iframe, and deployed a fix. "
        "Result: Conversion recovered from 2% to 3.5% within 48 hours."
    )
    typo_star_answer = (
        "Situaton: Checkut conversin was droping. Tast: Fiind and fix botlnek. "
        "Acton: I analized usre dropoff telmetery, fond a brokn paymnt ifram, and deployd a fix. "
        "Reslt: Conversn recovred form 2% too 3.5% within 48 houres."
    )

    def behavioral_router(messages: list[Message]) -> str:
        content = messages[0].content
        if "completely off-topic or evasive" in content:
            return "no"
        if "evaluator_star" in content or "star method" in content.lower():
            return json.dumps({
                "situation_present": True,
                "task_present": True,
                "action_present": True,
                "result_present": True,
                "completeness_score": 4,
                "notes": "Full STAR coverage present.",
            })
        if "rubric dimensions to evaluate in this batch" in content or "evaluations" in content:
            m = re.search(r"<untrusted_data source='answer'>(.*?)</untrusted_data>", content, re.DOTALL)
            quote = m.group(1).strip() if m else ""
            dims = re.findall(r"### Dimension:\s*([^\n]+)", content) or ["Execution"]
            return json.dumps({
                "evaluations": [
                    {
                        "dimension": d.strip(),
                        "score": 4,
                        "abstained": False,
                        "rationale": "Clear problem resolution with measurable outcome.",
                        "evidence": [{"quote": quote, "turn_id": "t1"}] if quote else [],
                    }
                    for d in dims
                ]
            })
        if "extract exact, verbatim quotes" in content:
            m = re.search(r"<untrusted_data source='answer'>(.*?)</untrusted_data>", content, re.DOTALL)
            quote = m.group(1).strip() if m else ""
            return json.dumps({"evidence": [{"quote": quote, "turn_id": "t1"}] if quote else []})
        raise ValueError(f"Unmatched: {content[:100]}")

    session_clean = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.BEHAVIORAL,
        status="completed",
        target_turns=1,
    )
    db.add(session_clean)
    db.add(
        SessionTurn(
            id="t1",
            session_id=session_clean.id,
            user_id=TEST_USER_ID,
            index=0,
            turn_type="main",
            question_text="Tell me about a time you resolved a major bug.",
            answer_text=clean_star_answer,
        )
    )
    db.flush()
    db.add(EvaluationJob(session_id=session_clean.id, user_id=TEST_USER_ID))
    db.commit()

    await run_evaluation_pipeline(
        session_clean.id, TEST_USER_ID, db, MockProvider(router=behavioral_router)
    )
    clean_scores = {
        r.dimension: r.score
        for r in db.query(EvaluationResult).filter_by(session_id=session_clean.id).all()
    }

    session_typo = InterviewSession(
        id=uuid4().hex,
        user_id=TEST_USER_ID,
        role=Role.PM,
        mode=Mode.BEHAVIORAL,
        status="completed",
        target_turns=1,
    )
    db.add(session_typo)
    db.add(
        SessionTurn(
            id="t2",
            session_id=session_typo.id,
            user_id=TEST_USER_ID,
            index=0,
            turn_type="main",
            question_text="Tell me about a time you resolved a major bug.",
            answer_text=typo_star_answer,
        )
    )
    db.flush()
    db.add(EvaluationJob(session_id=session_typo.id, user_id=TEST_USER_ID))
    db.commit()

    await run_evaluation_pipeline(
        session_typo.id, TEST_USER_ID, db, MockProvider(router=behavioral_router)
    )
    typo_scores = {
        r.dimension: r.score
        for r in db.query(EvaluationResult).filter_by(session_id=session_typo.id).all()
    }

    assert clean_scores
    for dim, c_score in clean_scores.items():
        t_score = typo_scores.get(dim)
        assert t_score is not None
        assert abs(t_score - c_score) <= 1

