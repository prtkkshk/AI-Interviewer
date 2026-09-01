from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from app.ai.mock import MockProvider
from app.models.enums import Mode, Role
from app.models.evaluation import EvaluationJob, EvaluationResult
from app.models.user import User
from app.services.evaluation_service import run_evaluation_pipeline
from app.services.question_service import load_seed_bank
from app.services.session_service import create_session, submit_answer
from tests.conftest import TEST_USER_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [Role.PM, Role.AI_PM])
@pytest.mark.parametrize("mode", [Mode.STANDARD, Mode.PRODUCT_SENSE, Mode.METRICS, Mode.BEHAVIORAL])
async def test_end_to_end_role_mode_matrix(
    db: Session, provider: MockProvider, role: Role, mode: Mode
):
    """Assert all 8 combinations of (Role x Mode) run end-to-end through interview & eval."""
    load_seed_bank(db)

    def router(messages: list) -> str:
        text = messages[-1].content
        if "Determine if the candidate's question matches" in text or "locked_clues" in text:
            return '{"clue_id": null}'
        if "Respond neutrally in character" in text:
            return '{"interviewer_response": "I do not have specific data on that."}'
        if "role_target" in text:
            return (
                '{"role_target": "Mock Role", "resume_evidence": [], '
                '"jd_emphasis": [], "skills": ["Mocking"], "notes": ""}'
            )
        return "What metric would tell you that worked?"

    provider._router = router

    # Ensure user exists
    user = db.query(User).filter_by(id=TEST_USER_ID).first()
    if not user:
        user = User(id=TEST_USER_ID, email="test@example.com", password_hash="hash")
        db.add(user)
        db.commit()

    # 1. Create session with PRD-compliant target_turns = 5
    session = await create_session(
        db,
        provider,
        user_id=TEST_USER_ID,
        role=role,
        mode=mode,
        target_turns=5,
    )
    assert session is not None
    assert session.role == role.value
    assert session.mode == mode.value
    assert len(session.turns) >= 1

    # 2. Complete turns
    for _ in range(5):
        turn = session.turns[-1]
        res = await submit_answer(
            db,
            provider,
            session_id=session.id,
            user_id=TEST_USER_ID,
            answer_text=f"A structured answer addressing {turn.question_text}",
        )
        if res.finished:
            break

    # 3. Create evaluation job and run evaluation pipeline
    job = EvaluationJob(session_id=session.id, user_id=TEST_USER_ID, status="pending")
    db.add(job)
    db.commit()

    await run_evaluation_pipeline(session.id, TEST_USER_ID, db, provider)

    # 4. Assert evaluation results created and job succeeded
    db.refresh(job)
    assert job.status == "succeeded"

    results = db.query(EvaluationResult).filter_by(session_id=session.id).all()
    assert len(results) > 0
