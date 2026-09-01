from __future__ import annotations

import pytest

from app.ai.mock import MockProvider
from app.errors import NotFound, SessionAlreadyComplete
from app.models.enums import SessionStatus, TurnType
from app.services import session_service
from tests.conftest import OTHER_USER_ID, TEST_USER_ID

LONG_ANSWER = " ".join(["I would start by segmenting the users and defining success"] * 8)
SHORT_ANSWER = "I would look at the data."


async def test_create_session_asks_first_question(db, provider):
    session = await session_service.create_session(
        db, provider, user_id=TEST_USER_ID, role="pm", target_turns=6
    )
    assert session.status == SessionStatus.IN_PROGRESS
    assert len(session.turns) == 1
    assert session.turns[0].turn_type == TurnType.MAIN
    assert session.turns[0].question_text


async def test_target_turns_is_clamped_to_prd_range(db, provider):
    with pytest.raises(ValueError):
        await session_service.create_session(
            db, provider, user_id=TEST_USER_ID, role="pm", target_turns=12
        )
    with pytest.raises(ValueError):
        await session_service.create_session(
            db, provider, user_id=TEST_USER_ID, role="pm", target_turns=2
        )


async def test_full_session_completes_at_target_turns(db, provider):
    session = await session_service.create_session(
        db, provider, user_id=TEST_USER_ID, role="pm", target_turns=5
    )
    finished = False
    for _ in range(5):
        result = await session_service.submit_answer(
            db,
            provider,
            session_id=session.id,
            user_id=TEST_USER_ID,
            answer_text=LONG_ANSWER,
        )
        finished = result.finished
    assert finished is True
    db.refresh(session)
    assert session.status == SessionStatus.COMPLETED
    assert session.ended_at is not None
    assert sum(1 for t in session.turns if t.answer_text) == 5


async def test_thin_answer_earns_one_follow_up_only(db, provider):
    session = await session_service.create_session(
        db, provider, user_id=TEST_USER_ID, role="pm", target_turns=8
    )

    first = await session_service.submit_answer(
        db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text=SHORT_ANSWER
    )
    assert first.turn is not None
    assert first.turn.turn_type == TurnType.FOLLOW_UP

    second = await session_service.submit_answer(
        db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text=SHORT_ANSWER
    )
    assert second.turn is not None
    # A follow-up never begets another follow-up: max one probe per main question.
    assert second.turn.turn_type == TurnType.MAIN


async def test_substantial_answer_moves_to_next_main_question(db, provider):
    session = await session_service.create_session(
        db, provider, user_id=TEST_USER_ID, role="pm", target_turns=8
    )
    result = await session_service.submit_answer(
        db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text=LONG_ANSWER
    )
    assert result.turn is not None
    assert result.turn.turn_type == TurnType.MAIN
    assert result.turn.question_id is not None


async def test_turns_are_sequentially_indexed(db, provider):
    session = await session_service.create_session(
        db, provider, user_id=TEST_USER_ID, role="pm", target_turns=6
    )
    for _ in range(3):
        await session_service.submit_answer(
            db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text=LONG_ANSWER
        )
    db.refresh(session)
    assert [t.index for t in session.turns] == list(range(len(session.turns)))


async def test_answering_a_completed_session_raises(db, provider):
    session = await session_service.create_session(
        db, provider, user_id=TEST_USER_ID, role="pm", target_turns=5
    )
    for _ in range(5):
        await session_service.submit_answer(
            db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text=LONG_ANSWER
        )
    with pytest.raises(SessionAlreadyComplete):
        await session_service.submit_answer(
            db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text=LONG_ANSWER
        )


async def test_another_user_cannot_read_the_session(db, provider):
    """Isolation is designed in from Phase 1 even though auth lands in Phase 8."""
    session = await session_service.create_session(db, provider, user_id=TEST_USER_ID, role="pm")
    with pytest.raises(NotFound):
        session_service.get_session(db, session_id=session.id, user_id=OTHER_USER_ID)


async def test_main_questions_do_not_repeat_within_a_session(db, provider):
    session = await session_service.create_session(
        db, provider, user_id=TEST_USER_ID, role="pm", target_turns=8
    )
    for _ in range(7):
        await session_service.submit_answer(
            db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text=LONG_ANSWER
        )
    db.refresh(session)
    main_ids = [t.question_id for t in session.turns if t.turn_type == TurnType.MAIN]
    assert len(main_ids) == len(set(main_ids))


async def test_selection_spreads_across_competencies(db, provider):
    from app.models import QuestionBank

    session = await session_service.create_session(
        db, provider, user_id=TEST_USER_ID, role="pm", target_turns=5
    )
    for _ in range(4):
        await session_service.submit_answer(
            db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text=LONG_ANSWER
        )
    db.refresh(session)
    ids = [t.question_id for t in session.turns if t.question_id]
    competencies = [db.get(QuestionBank, qid).competency for qid in ids]
    # Four questions should not all come from one competency bucket.
    assert len(set(competencies)) >= 3


async def test_follow_up_question_is_cleaned(db):
    mock_cov = (
        '{"targeted_dimensions": [], "turn_quality": "weak", "summary_of_answer": "Short answer."}'
    )
    follow_up_text = 'Follow-up: "Which users specifically? And why those? And how would you know?"'
    provider = MockProvider(responses=[mock_cov, follow_up_text])
    session = await session_service.create_session(
        db, provider, user_id=TEST_USER_ID, role="pm", target_turns=8
    )
    result = await session_service.submit_answer(
        db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text=SHORT_ANSWER
    )
    assert result.turn is not None
    text = result.turn.question_text
    assert not text.lower().startswith("follow-up")
    assert text.count("?") == 1


# --- API contract ---------------------------------------------------------


def test_api_create_and_answer(client):
    created = client.post(
        "/api/sessions", json={"role": "pm", "mode": "standard", "target_turns": 5}
    )
    assert created.status_code == 201
    session_id = created.json()["id"]
    assert created.json()["answered_count"] == 0

    answered = client.post(f"/api/sessions/{session_id}/turns", json={"answer_text": LONG_ANSWER})
    assert answered.status_code == 200
    body = answered.json()
    assert body["finished"] is False
    assert body["next_turn"]["answer_text"] is None
    assert body["session"]["answered_count"] == 1


def test_api_hides_hidden_state(client):
    created = client.post("/api/sessions", json={"role": "pm"})
    body = client.get(f"/api/sessions/{created.json()['id']}").json()
    serialized = str(body)
    for hidden in ("pushback_state", "scenario_state", "follow_up_queue", "hidden_root_cause"):
        assert hidden not in serialized


def test_api_rejects_out_of_range_turn_count(client):
    assert client.post("/api/sessions", json={"role": "pm", "target_turns": 20}).status_code == 422


def test_api_unknown_session_is_404(client):
    assert client.get("/api/sessions/does-not-exist").status_code == 404


async def test_delete_session_removes_session_and_children(db, provider):
    from app.models.evaluation import EvaluationJob

    session = await session_service.create_session(
        db, provider, user_id=TEST_USER_ID, role="pm", target_turns=5
    )
    session_id = session.id
    await session_service.submit_answer(
        db, provider, session_id=session_id, user_id=TEST_USER_ID, answer_text=LONG_ANSWER
    )
    db.add(EvaluationJob(session_id=session_id, user_id=TEST_USER_ID))
    db.commit()

    session_service.delete_session(db, session_id=session_id, user_id=TEST_USER_ID)

    with pytest.raises(NotFound):
        session_service.get_session(db, session_id=session_id, user_id=TEST_USER_ID)
    # Turns cascade via the ORM relationship; the eval job via DB ON DELETE CASCADE.
    assert db.query(EvaluationJob).filter_by(session_id=session_id).first() is None


async def test_delete_session_rejects_other_users_session(db, provider):
    session = await session_service.create_session(
        db, provider, user_id=OTHER_USER_ID, role="pm", target_turns=5
    )
    with pytest.raises(NotFound):
        session_service.delete_session(db, session_id=session.id, user_id=TEST_USER_ID)
    # Still there for its real owner.
    assert session_service.get_session(db, session_id=session.id, user_id=OTHER_USER_ID)


def test_api_delete_session(client):
    session_id = client.post("/api/sessions", json={"role": "pm"}).json()["id"]
    assert client.get(f"/api/sessions/{session_id}").status_code == 200

    deleted = client.delete(f"/api/sessions/{session_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": session_id}

    assert client.get(f"/api/sessions/{session_id}").status_code == 404
    assert session_id not in [s["id"] for s in client.get("/api/sessions").json()["items"]]


def test_api_delete_unknown_session_is_404(client):
    assert client.delete("/api/sessions/does-not-exist").status_code == 404


def test_health(client):
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["model_profile"] == "mock"
