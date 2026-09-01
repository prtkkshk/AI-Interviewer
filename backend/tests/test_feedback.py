from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.models.feedback import FeedbackSubmission
from app.models.session import InterviewSession
from app.services.auth_service import register_user
from tests.conftest import TEST_USER_ID


@pytest.fixture
def mock_session(db: Session) -> InterviewSession:
    sess = InterviewSession(
        user_id=TEST_USER_ID,
        role="pm",
        mode="standard",
        status="completed",
        target_turns=5,
    )
    db.add(sess)
    db.commit()
    db.refresh(sess)
    return sess


def test_submit_feedback_happy_path(
    client: TestClient, db: Session, mock_session: InterviewSession
):
    payload = {
        "rating": 5,
        "harder_than_chatgpt": True,
        "free_text": "The pushback made me really think about tradeoffs!",
    }
    resp = client.post(f"/api/sessions/{mock_session.id}/feedback", json=payload)
    assert resp.status_code == 201
    data = resp.json()
    assert data["session_id"] == mock_session.id
    assert data["rating"] == 5
    assert data["harder_than_chatgpt"] is True
    assert data["free_text"] == "The pushback made me really think about tradeoffs!"

    # Verify persisted in database
    fb = db.query(FeedbackSubmission).filter_by(session_id=mock_session.id).first()
    assert fb is not None
    assert fb.user_id == TEST_USER_ID
    assert fb.rating == 5
    assert fb.harder_than_chatgpt is True


def test_get_feedback(client: TestClient, db: Session, mock_session: InterviewSession):
    fb = FeedbackSubmission(
        user_id=TEST_USER_ID,
        session_id=mock_session.id,
        rating=4,
        harder_than_chatgpt=False,
        free_text="Good exercise.",
    )
    db.add(fb)
    db.commit()

    resp = client.get(f"/api/sessions/{mock_session.id}/feedback")
    assert resp.status_code == 200
    data = resp.json()
    assert data["rating"] == 4
    assert data["harder_than_chatgpt"] is False
    assert data["free_text"] == "Good exercise."


def test_submit_feedback_invalid_rating(client: TestClient, mock_session: InterviewSession):
    # Rating < 1
    resp = client.post(
        f"/api/sessions/{mock_session.id}/feedback",
        json={"rating": 0, "harder_than_chatgpt": True},
    )
    assert resp.status_code == 422

    # Rating > 5
    resp = client.post(
        f"/api/sessions/{mock_session.id}/feedback",
        json={"rating": 6, "harder_than_chatgpt": True},
    )
    assert resp.status_code == 422


def test_submit_feedback_nonexistent_session(client: TestClient):
    resp = client.post(
        "/api/sessions/nonexistent_id/feedback",
        json={"rating": 4, "harder_than_chatgpt": True},
    )
    assert resp.status_code == 404


def test_feedback_isolation(db: Session, client: TestClient):
    # Create User B session and feedback
    user_b = register_user(db, "feedback_user_b@example.com", "password123", "User B")
    sess_b = InterviewSession(
        user_id=user_b.id,
        role="pm",
        mode="standard",
        status="completed",
        target_turns=5,
    )
    db.add(sess_b)
    db.flush()
    fb_b = FeedbackSubmission(
        user_id=user_b.id,
        session_id=sess_b.id,
        rating=5,
        harder_than_chatgpt=True,
        free_text="User B secret feedback",
    )
    db.add(fb_b)
    db.commit()

    # User A (client) tries to access User B's feedback
    resp = client.get(f"/api/sessions/{sess_b.id}/feedback")
    assert resp.status_code == 404

    # User A tries to post feedback to User B's session
    resp = client.post(
        f"/api/sessions/{sess_b.id}/feedback",
        json={"rating": 3, "harder_than_chatgpt": False},
    )
    assert resp.status_code == 404
