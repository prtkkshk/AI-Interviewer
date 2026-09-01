import pytest

from app.ai.interviewer import InterviewState, generate_follow_up
from app.ai.mock import MockProvider
from app.models import SessionTurn
from app.models.enums import Mode, Role, TurnType
from app.services.session_service import _decide_next_turn


@pytest.mark.asyncio
async def test_star_gap_detection(provider):
    # The `provider` fixture ships with a default `_router` (see conftest.py), and MockProvider
    # prefers `_router` over `_responses` whenever a router is set -- so setting `_responses`
    # alone silently does nothing here. Clear the router first, matching how a fresh
    # MockProvider(responses=[...]) behaves elsewhere in the suite.
    provider._router = None
    provider._responses = ["What was the result of that action?"]

    state = InterviewState(
        session_id="s1",
        role=Role.PM,
        mode=Mode.BEHAVIORAL,
        target_turns=6,
    )

    text = await generate_follow_up(
        provider,
        state,
        "Tell me about a time you failed.",
        "I missed a deadline once. I just worked harder next time.",
    )
    assert text == "What was the result of that action?"


@pytest.mark.asyncio
async def test_no_follow_up_when_complete(provider):
    provider._router = None
    provider._responses = ["NO_FOLLOW_UP"]

    state = InterviewState(
        session_id="s1",
        role=Role.PM,
        mode=Mode.BEHAVIORAL,
        target_turns=6,
    )

    text = await generate_follow_up(
        provider,
        state,
        "Tell me about a time you failed.",
        "Situation, Task, Action, Result. All good.",
    )
    assert text is None


@pytest.mark.asyncio
async def test_behavioral_prompt_actually_carries_the_real_answer():
    """Regression test: interviewer_behavioral.md used to be written with {{ jinja }}
    placeholders, but Prompt.render() is Python str.format(), which treats doubled braces as
    LITERAL escaped characters, not substitution points. The rendered prompt therefore never
    contained the real role, question, or -- critically -- the candidate's actual answer; the
    model was silently asked to STAR-gap-check literal placeholder text instead. This never
    raised (str.format() doesn't error on `{{x}}`), so it read as "working" in manual runs.
    Assert on the literal content the model actually receives, not just the mocked reply.
    """
    captured = {}

    def router(messages):
        captured["content"] = messages[-1].content
        return "NO_FOLLOW_UP"

    provider = MockProvider(router=router)

    state = InterviewState(
        session_id="s1",
        role=Role.AI_PM,
        mode=Mode.BEHAVIORAL,
        target_turns=6,
        candidate_profile={"role_target": "AI Associate PM"},
    )

    await generate_follow_up(
        provider,
        state,
        "Tell me about a time you disagreed with a stakeholder.",
        "I once pushed back on a launch date because the QA signal was bad.",
    )

    content = captured["content"]
    assert "{{" not in content and "}}" not in content
    assert "Tell me about a time you disagreed with a stakeholder." in content
    assert "I once pushed back on a launch date because the QA signal was bad." in content
    assert "AI Product Manager" in content  # state.role_label for Role.AI_PM
    assert "AI Associate PM" in content  # candidate_profile flowed into profile_context


@pytest.mark.asyncio
async def test_one_follow_up_clamp(db, provider):
    from app.models import InterviewSession, User
    from app.services.question_service import load_seed_bank

    load_seed_bank(db)

    user = User(id="u1", email="test@test.com", password_hash="hash")
    db.add(user)
    db.commit()

    test_session = InterviewSession(
        user_id="u1",
        role=Role.PM,
        mode=Mode.BEHAVIORAL,
        status="in_progress",
        target_turns=6,
        model_profile="fast",
        model_name="test",
    )
    db.add(test_session)
    db.commit()

    state = InterviewState(
        session_id=test_session.id,
        role=Role.PM,
        mode=Mode.BEHAVIORAL,
        target_turns=6,
    )

    answered_turn = SessionTurn(
        session_id=test_session.id,
        user_id=test_session.user_id,
        index=1,
        turn_type=TurnType.FOLLOW_UP,
        question_text="What was the result?",
        answer_text="The result was great.",
    )
    db.add(answered_turn)
    db.commit()

    provider._responses = ["Next variant"]
    next_turn = await _decide_next_turn(db, provider, test_session, state, answered_turn)
    assert next_turn.turn_type == TurnType.MAIN
