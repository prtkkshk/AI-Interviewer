from fastapi.testclient import TestClient


def test_unapproved_profile_blocks_session(client: TestClient, db):
    # Create profile
    resp = client.post("/api/profiles", json={"resume_text": "Alice", "jd_text": "PM"})
    assert resp.status_code == 200
    profile_id = resp.json()["id"]

    # Try to start session with unapproved profile
    resp = client.post(
        "/api/sessions",
        json={"role": "pm", "mode": "standard", "target_turns": 6, "profile_id": profile_id},
    )
    assert resp.status_code == 409
    assert resp.json()["code"] == "profile_not_approved"

    # Approve profile
    resp = client.post(f"/api/profiles/{profile_id}/approve")
    assert resp.status_code == 200
    assert resp.json()["is_approved"] is True

    # Start session
    resp = client.post(
        "/api/sessions",
        json={"role": "pm", "mode": "standard", "target_turns": 6, "profile_id": profile_id},
    )
    assert resp.status_code == 201


def test_profile_revisions_append(client: TestClient, db):
    resp = client.post("/api/profiles", json={"resume_text": "Bob", "jd_text": "Dev"})
    assert resp.status_code == 200
    profile_id = resp.json()["id"]
    version_1 = resp.json()["version"]

    resp = client.patch(
        f"/api/profiles/{profile_id}",
        json={
            "structured_profile": {
                "role_target": "Senior Dev",
                "resume_evidence": [],
                "jd_emphasis": [],
                "skills": ["Python"],
                "notes": "",
            }
        },
    )
    assert resp.status_code == 200
    assert resp.json()["version"] == version_1 + 1
    assert resp.json()["structured_profile"]["skills"] == ["Python"]

    from app.models.profile import CandidateProfileRevision

    revisions = db.query(CandidateProfileRevision).filter_by(profile_id=profile_id).all()
    assert len(revisions) == 2
    assert revisions[0].version == 1
    assert revisions[1].version == 2


def test_snapshot_immutability(client: TestClient, db):
    resp = client.post("/api/profiles", json={"resume_text": "Charlie", "jd_text": "CTO"})
    profile_id = resp.json()["id"]

    client.post(f"/api/profiles/{profile_id}/approve")

    resp = client.post(
        "/api/sessions", json={"role": "pm", "mode": "standard", "profile_id": profile_id}
    )
    session_id = resp.json()["id"]

    from app.models.session import InterviewSession

    session = db.query(InterviewSession).filter_by(id=session_id).first()
    original_snapshot = session.profile_snapshot

    client.patch(
        f"/api/profiles/{profile_id}",
        json={
            "structured_profile": {
                "role_target": "CEO",
                "resume_evidence": [],
                "jd_emphasis": [],
                "skills": ["Hacking"],
                "notes": "",
            }
        },
    )

    db.refresh(session)
    assert session.profile_snapshot == original_snapshot
    assert session.profile_snapshot["role_target"] != "CEO"
