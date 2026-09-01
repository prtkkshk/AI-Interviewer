import pytest

from app.models.enums import Mode, Role
from app.models.session import SessionState
from app.services.session_service import create_session, submit_answer
from tests.conftest import TEST_USER_ID

# These three tests script their entire conversation (clue ids, "Tuesday", "referral link
# broke", etc.) around the metrics_signup_drop_01 (pm_01) scenario specifically. Which PM
# scenario get_next_scenario() actually returns is now deterministic (ordered by
# ScenarioBank.id -- see scenario_service.py) but that order is NOT pm_01 first alphabetically,
# so we pin the session to pm_01 directly after creation rather than depend on selection order.
PM_01_SCENARIO_ID = "metrics_signup_drop_01"


def _force_scenario(db, session_id: str, scenario_id: str) -> None:
    state_row = db.get(SessionState, session_id)
    # Plain JSON column, no Mutable wrapper -- reassign the dict (not mutate in place) so
    # SQLAlchemy actually notices the change and flushes it.
    state_row.scenario_state = {**state_row.scenario_state, "scenario_id": scenario_id}
    db.commit()


@pytest.mark.asyncio
async def test_metrics_perfect_investigation(db, provider):
    def router(messages):
        prompt_text = messages[0].content
        if "Determine if the candidate's question matches" in prompt_text:
            return '{"clue_id": "c_timing"}'
        elif "Respond neutrally in character" in prompt_text:
            return '{"interviewer_response": "I do not have data on that."}'
        return "{}"

    provider._router = router

    session = await create_session(
        db, provider, user_id=TEST_USER_ID, role=Role.PM, mode=Mode.METRICS, target_turns=6
    )
    _force_scenario(db, session.id, PM_01_SCENARIO_ID)

    res1 = await submit_answer(
        db,
        provider,
        session_id=session.id,
        user_id=TEST_USER_ID,
        answer_text="When did the drop start?",
    )
    assert not res1.finished
    assert res1.turn
    assert "Tuesday" in res1.turn.question_text

    await submit_answer(
        db,
        provider,
        session_id=session.id,
        user_id=TEST_USER_ID,
        answer_text="What is the platform split?",
    )
    await submit_answer(
        db,
        provider,
        session_id=session.id,
        user_id=TEST_USER_ID,
        answer_text="What channel did they come from?",
    )
    await submit_answer(
        db,
        provider,
        session_id=session.id,
        user_id=TEST_USER_ID,
        answer_text="Did we deploy anything?",
    )
    res5 = await submit_answer(
        db,
        provider,
        session_id=session.id,
        user_id=TEST_USER_ID,
        answer_text="I think the referral link broke.",
    )

    assert res5.turn
    assert res5.turn.turn_type == "clue_reveal"
    assert "referral link" in res5.turn.question_text.lower()


@pytest.mark.asyncio
async def test_metrics_bad_investigation_hits_budget(db, provider):
    def router(messages):
        prompt_text = messages[0].content
        if "Determine if the candidate's question matches" in prompt_text:
            return '{"clue_id": null}'
        elif "Respond neutrally in character" in prompt_text:
            return '{"interviewer_response": "I do not have data on that."}'
        return "{}"

    provider._router = router

    session = await create_session(
        db, provider, user_id=TEST_USER_ID, role=Role.PM, mode=Mode.METRICS, target_turns=5
    )
    _force_scenario(db, session.id, PM_01_SCENARIO_ID)

    for _ in range(3):
        res = await submit_answer(
            db,
            provider,
            session_id=session.id,
            user_id=TEST_USER_ID,
            answer_text="Something unrelated",
        )
        assert not res.finished
        assert res.turn.turn_type == "main"

    res4 = await submit_answer(
        db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text="Still unrelated"
    )

    assert res4.turn
    assert res4.turn.turn_type == "clue_reveal"
    assert "broke" in res4.turn.question_text.lower()


@pytest.mark.asyncio
async def test_hidden_root_cause_never_leaks(db, provider):
    def router(messages):
        for m in messages:
            if "referral link broke after a URL-structure change" in m.content:
                raise ValueError("Root cause leaked into prompt!")

        prompt_text = messages[0].content
        if "Determine if the candidate's question matches" in prompt_text:
            return '{"clue_id": null}'
        elif "Respond neutrally in character" in prompt_text:
            return '{"interviewer_response": "Neutral answer."}'
        return "{}"

    provider._router = router

    session = await create_session(
        db, provider, user_id=TEST_USER_ID, role=Role.PM, mode=Mode.METRICS, target_turns=5
    )
    # Without pinning this, a non-pm_01 scenario could get selected and the leak check below
    # would never actually exercise pm_01's root-cause string -- passing vacuously instead of
    # verifying anything.
    _force_scenario(db, session.id, PM_01_SCENARIO_ID)

    res1 = await submit_answer(
        db, provider, session_id=session.id, user_id=TEST_USER_ID, answer_text="Unrelated"
    )

    assert "referral link broke" not in res1.turn.question_text

    from app.routers.sessions import _to_out

    out = _to_out(session)
    dump = out.model_dump_json()
    assert "referral link broke" not in dump
