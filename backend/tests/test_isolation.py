import pytest
from fastapi.testclient import TestClient

from app.models.auth import UserSession
from app.models.evaluation import CompetencySnapshot, EvaluationJob, EvaluationResult, GuardrailFlag
from app.models.feedback import FeedbackSubmission
from app.models.profile import CandidateProfile, CandidateProfileRevision
from app.models.session import InterviewSession, SessionState, SessionTurn
from app.models.user import User
from app.services.auth_service import create_session, delete_account, register_user
from tests.conftest import TEST_USER_ID


@pytest.fixture
def user_a_client(db, client: TestClient):
    user_a = register_user(db, "usera@example.com", "password123", "User A")
    token = create_session(db, user_a)
    client.cookies.set("session_token", token)
    return client, user_a


@pytest.fixture
def user_b(db):
    user_b = register_user(db, "userb@example.com", "password123", "User B")
    return user_b


def test_profile_isolation(user_a_client, user_b, db):
    client, user_a = user_a_client
    prof = CandidateProfile(
        user_id=user_b.id, raw_resume_text="", raw_jd_text="", structured_profile={}, version=1
    )
    db.add(prof)
    db.commit()
    res = client.get(f"/api/profiles/{prof.id}")
    assert res.status_code == 404


def test_session_isolation(user_a_client, user_b, db):
    client, user_a = user_a_client
    sess = InterviewSession(user_id=user_b.id, role="pm", mode="standard", target_turns=5)
    db.add(sess)
    db.commit()
    res = client.get(f"/api/sessions/{sess.id}")
    assert res.status_code == 404


def test_evaluation_isolation(user_a_client, user_b, db):
    client, user_a = user_a_client
    sess = InterviewSession(user_id=user_b.id, role="pm", mode="standard", target_turns=5)
    job = EvaluationJob(session_id=sess.id, user_id=user_b.id, status="succeeded", progress=100)
    db.add_all([sess, job])
    db.commit()
    res = client.get(f"/api/sessions/{sess.id}/evaluation")
    assert res.status_code == 404


def test_account_deletion_cascades(user_b, db):
    create_session(db, user_b)
    prof = CandidateProfile(
        user_id=user_b.id, raw_resume_text="", raw_jd_text="", structured_profile={}, version=1
    )
    db.add(prof)
    db.flush()
    rev = CandidateProfileRevision(
        profile_id=prof.id, version=1, structured_profile={}, edited_by="system"
    )
    sess = InterviewSession(user_id=user_b.id, role="pm", mode="standard", target_turns=5)
    db.add_all([rev, sess])
    db.flush()
    turn = SessionTurn(
        session_id=sess.id, user_id=user_b.id, index=0, turn_type="main", question_text="Q"
    )
    state = SessionState(session_id=sess.id)
    job = EvaluationJob(session_id=sess.id, user_id=user_b.id, status="queued", progress=0)
    res = EvaluationResult(
        session_id=sess.id,
        user_id=user_b.id,
        dimension="relevance",
        abstained=True,
        rationale="",
        confidence="low",
    )
    flag = GuardrailFlag(
        session_id=sess.id,
        user_id=user_b.id,
        type="empty_answer",
        severity="info",
        detail={},
        shown_to_user=True,
    )
    # One snapshot attached to the session (would also be caught by the FK
    # cascade off InterviewSession) and one with no session_id at all, which
    # only the explicit user_id delete in _USER_SCOPED_TABLES_ORDER catches.
    snap_with_session = CompetencySnapshot(
        user_id=user_b.id, role="pm", competency="relevance", score=3, session_id=sess.id
    )
    snap_without_session = CompetencySnapshot(
        user_id=user_b.id, role="pm", competency="structure", score=4, session_id=None
    )
    fb = FeedbackSubmission(
        user_id=user_b.id,
        session_id=sess.id,
        rating=5,
        harder_than_chatgpt=True,
        free_text="Feedback B",
    )
    db.add_all([turn, state, job, res, flag, snap_with_session, snap_without_session, fb])
    db.commit()

    prof_id = prof.id
    sess_id = sess.id

    delete_account(db, user_b.id)

    assert db.query(User).filter_by(id=user_b.id).count() == 0
    assert db.query(UserSession).filter_by(user_id=user_b.id).count() == 0
    assert db.query(CandidateProfile).filter_by(user_id=user_b.id).count() == 0
    assert db.query(CandidateProfileRevision).filter_by(profile_id=prof_id).count() == 0
    assert db.query(InterviewSession).filter_by(user_id=user_b.id).count() == 0
    assert db.query(SessionTurn).filter_by(user_id=user_b.id).count() == 0
    assert db.query(SessionState).filter_by(session_id=sess_id).count() == 0
    assert db.query(EvaluationJob).filter_by(user_id=user_b.id).count() == 0
    assert db.query(EvaluationResult).filter_by(user_id=user_b.id).count() == 0
    assert db.query(GuardrailFlag).filter_by(user_id=user_b.id).count() == 0
    assert db.query(CompetencySnapshot).filter_by(user_id=user_b.id).count() == 0
    assert db.query(FeedbackSubmission).filter_by(user_id=user_b.id).count() == 0


def test_sessions_history_isolation(user_a_client, user_b, db):
    client, user_a = user_a_client
    sess = InterviewSession(user_id=user_b.id, role="pm", mode="standard", target_turns=5)
    db.add(sess)
    db.commit()
    res = client.get("/api/sessions")
    assert res.status_code == 200
    assert len(res.json()["items"]) == 0


def test_competency_isolation(user_a_client, user_b, db):
    client, user_a = user_a_client
    snap = CompetencySnapshot(user_id=user_b.id, role="pm", competency="relevance", score=4)
    db.add(snap)
    db.commit()
    res = client.get("/api/competency?role=pm")
    assert res.status_code == 200
    assert len(res.json()["series"]) == 0


def test_sessions_history_reports_evaluation_status_separately_from_session_status(
    user_a_client, db
):
    """InterviewSession.status (created/in_progress/completed/...) and
    EvaluationJob.status (queued/running/succeeded/failed) are different
    vocabularies on different tables. The frontend's "has this session been
    evaluated" checks (CompetencyPage's cold-start gate, HistoryPage's badge)
    depend on GET /api/sessions exposing the job status under its own field
    rather than the caller comparing session.status to job-status strings.
    """
    client, user_a = user_a_client
    # The `client` fixture pins current_user_id to TEST_USER_ID regardless of
    # the cookie set by user_a_client (see tests/conftest.py), so the session
    # under test must belong to TEST_USER_ID to be visible on this client.
    sess = InterviewSession(user_id=TEST_USER_ID, role="pm", mode="standard", target_turns=5)
    db.add(sess)
    db.flush()
    job = EvaluationJob(session_id=sess.id, user_id=TEST_USER_ID, status="succeeded", progress=100)
    db.add(job)
    db.commit()

    res = client.get("/api/sessions")
    assert res.status_code == 200
    items = res.json()["items"]
    assert len(items) == 1
    assert items[0]["status"] != "succeeded"  # session status is never "succeeded"
    assert items[0]["evaluation_status"] == "succeeded"
