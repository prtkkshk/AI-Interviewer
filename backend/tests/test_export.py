from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.deps import current_user_id
from app.main import app
from app.models.evaluation import CompetencySnapshot, EvaluationJob, EvaluationResult, GuardrailFlag
from app.models.profile import CandidateProfile, CandidateProfileRevision
from app.models.session import InterviewSession, SessionTurn
from app.services.auth_service import register_user


@pytest.fixture
def user_a_client(db: Session, client: TestClient):
    user_a = register_user(db, "exporter_a@example.com", "password123", "User A")
    app.dependency_overrides[current_user_id] = lambda: user_a.id
    yield client, user_a
    # Reset back to default client override
    from tests.conftest import TEST_USER_ID

    app.dependency_overrides[current_user_id] = lambda: TEST_USER_ID


@pytest.fixture
def user_b(db: Session):
    return register_user(db, "exporter_b@example.com", "password123", "User B")


def test_export_happy_path(user_a_client, db: Session):
    client, user_a = user_a_client

    # Seed profile + revision
    prof = CandidateProfile(
        user_id=user_a.id,
        raw_resume_text="Resume A",
        raw_jd_text="JD A",
        structured_profile={"role_target": "PM"},
        is_approved=True,
        version=1,
    )
    db.add(prof)
    db.flush()
    rev = CandidateProfileRevision(
        profile_id=prof.id,
        version=1,
        structured_profile={"role_target": "PM"},
        edited_by="user",
    )
    db.add(rev)

    # Seed session + turn + job + result + guardrail flag
    sess = InterviewSession(
        user_id=user_a.id,
        role="pm",
        mode="standard",
        status="completed",
        target_turns=5,
    )
    db.add(sess)
    db.flush()

    turn = SessionTurn(
        session_id=sess.id,
        user_id=user_a.id,
        index=0,
        turn_type="main",
        question_text="Q1?",
        answer_text="A1.",
    )
    job = EvaluationJob(
        session_id=sess.id,
        user_id=user_a.id,
        status="succeeded",
        progress=100,
    )
    res = EvaluationResult(
        session_id=sess.id,
        user_id=user_a.id,
        dimension="Structure",
        score=4,
        confidence="high",
        rationale="Clear structure",
    )
    flag = GuardrailFlag(
        session_id=sess.id,
        user_id=user_a.id,
        type="contradiction",
        severity="info",
        shown_to_user=True,
    )
    snap = CompetencySnapshot(
        user_id=user_a.id,
        role="pm",
        competency="Structure",
        score=4,
        session_id=sess.id,
    )
    db.add_all([turn, job, res, flag, snap])
    db.commit()

    resp = client.get("/api/export")
    assert resp.status_code == 200
    data = resp.json()

    assert data["version"] == "1.0"
    assert data["user"]["email"] == "exporter_a@example.com"
    assert len(data["profiles"]) == 1
    assert data["profiles"][0]["raw_resume_text"] == "Resume A"
    assert len(data["profiles"][0]["revisions"]) == 1
    assert len(data["sessions"]) == 1
    assert data["sessions"][0]["turns"][0]["question_text"] == "Q1?"
    assert len(data["sessions"][0]["evaluation_results"]) == 1
    assert len(data["competency_snapshots"]) == 1


def test_export_data_isolation(user_a_client, user_b, db: Session):
    client, user_a = user_a_client

    # Seed data for User B
    prof_b = CandidateProfile(
        user_id=user_b.id,
        raw_resume_text="Resume B Secret",
        raw_jd_text="JD B Secret",
        structured_profile={"role_target": "AI PM"},
        is_approved=True,
        version=1,
    )
    sess_b = InterviewSession(
        user_id=user_b.id,
        role="ai_pm",
        mode="metrics",
        status="in_progress",
        target_turns=6,
    )
    db.add_all([prof_b, sess_b])
    db.commit()

    # User A requests export
    resp = client.get("/api/export")
    assert resp.status_code == 200
    data = resp.json()

    assert data["user"]["email"] == "exporter_a@example.com"
    # Ensure zero data from User B is present
    for prof in data["profiles"]:
        assert prof["raw_resume_text"] != "Resume B Secret"
    for s in data["sessions"]:
        assert s["id"] != sess_b.id
