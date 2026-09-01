"""Phase 9 competency tracking and EWMA trend tests (design.md s4.1, s9, implementation_plan.md Phase 9)."""

from datetime import datetime, timedelta
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.models.evaluation import CompetencySnapshot
from app.models.session import InterviewSession
from app.services.auth_service import register_user
from tests.conftest import TEST_USER_ID


def test_competency_ewma_calculation_worked_example(client: TestClient, db: Session):
    """Worked example:
    Scores for 'Problem Framing': [3, 4, 5]
    alpha = 0.4
    Session 1: score = 3 -> EWMA = 3.0
    Session 2: score = 4 -> EWMA = (0.4 * 4) + (0.6 * 3.0) = 1.6 + 1.8 = 3.4
    Session 3: score = 5 -> EWMA = (0.4 * 5) + (0.6 * 3.4) = 2.0 + 2.04 = 4.04
    """
    base_time = datetime(2026, 8, 1, 12, 0, 0)
    scores = [3, 4, 5]

    for i, s in enumerate(scores):
        sess = InterviewSession(
            id=f"sess_{i + 1}",
            user_id=TEST_USER_ID,
            role="pm",
            mode="standard",
            target_turns=5,
        )
        db.add(sess)
        db.flush()

        snap = CompetencySnapshot(
            id=uuid4().hex,
            user_id=TEST_USER_ID,
            role="pm",
            competency="Problem Framing",
            score=s,
            session_id=sess.id,
            created_at=base_time + timedelta(days=i),
        )
        db.add(snap)
    db.commit()

    resp = client.get("/api/competency?role=pm")
    assert resp.status_code == 200
    data = resp.json()
    assert data["role"] == "pm"

    series_map = {s["competency"]: s["data"] for s in data["series"]}
    assert "Problem Framing" in series_map
    pf_data = series_map["Problem Framing"]
    assert len(pf_data) == 3

    assert pf_data[0]["score"] == 3
    assert pf_data[0]["ewma"] == 3.0
    assert pf_data[0]["session_id"] == "sess_1"

    assert pf_data[1]["score"] == 4
    assert pf_data[1]["ewma"] == 3.4
    assert pf_data[1]["session_id"] == "sess_2"

    assert pf_data[2]["score"] == 5
    assert pf_data[2]["ewma"] == 4.04
    assert pf_data[2]["session_id"] == "sess_3"


def test_competency_user_isolation(client: TestClient, db: Session):
    """Snapshots of other users must never leak into current user's competency series."""
    user_other = register_user(db, "other@example.com", "password123", "Other User")

    snap_other = CompetencySnapshot(
        id=uuid4().hex,
        user_id=user_other.id,
        role="pm",
        competency="User Understanding",
        score=5,
        session_id=None,
        created_at=datetime.utcnow(),
    )
    db.add(snap_other)
    db.commit()

    resp = client.get("/api/competency?role=pm")
    assert resp.status_code == 200
    data = resp.json()
    assert all(s["competency"] != "User Understanding" for s in data["series"])
