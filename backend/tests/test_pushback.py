import pytest

from app.ai.interviewer import _PUSHBACK_PROMPT_NAMES, InterviewState
from app.ai.prompts import load_prompt
from app.ai.pushback import (
    AnswerQuality,
    PushbackClassification,
    PushbackStateModel,
    PushbackStateName,
    determine_next_state,
)
from app.models.enums import Mode, Role, TurnType
from app.services.session_service import create_session, submit_answer
from tests.conftest import TEST_USER_ID


def test_pushback_transition_open_to_probe():
    state = PushbackStateModel(state=PushbackStateName.OPEN)
    cls = PushbackClassification(answer_quality=AnswerQuality.STRONG, addressed_the_challenge=True)
    next_state = determine_next_state(state, cls)
    assert next_state.state == PushbackStateName.PROBE_ASSUMPTION
    assert (
        next_state.pushback_count == 0
    )  # not incremented on OPEN -> PROBE because they answered OPEN


def test_pushback_transition_escalate():
    state = PushbackStateModel(
        state=PushbackStateName.PROBE_ASSUMPTION, pushback_count=1, escalation_level=1
    )
    cls = PushbackClassification(
        answer_quality=AnswerQuality.ADEQUATE, addressed_the_challenge=True
    )
    next_state = determine_next_state(state, cls)
    assert next_state.state == PushbackStateName.INJECT_CONSTRAINT
    assert next_state.escalation_level == 2
    assert next_state.pushback_count == 2


def test_pushback_transition_evasive_repeat():
    state = PushbackStateModel(
        state=PushbackStateName.PROBE_ASSUMPTION,
        pushback_count=1,
        escalation_level=1,
        was_evasive=False,
    )
    cls = PushbackClassification(
        answer_quality=AnswerQuality.EVASIVE, addressed_the_challenge=False
    )
    next_state = determine_next_state(state, cls)
    assert next_state.state == PushbackStateName.PROBE_ASSUMPTION
    assert next_state.was_evasive is True
    assert next_state.escalation_level == 1
    assert next_state.pushback_count == 2


def test_pushback_transition_evasive_then_escalate():
    state = PushbackStateModel(
        state=PushbackStateName.PROBE_ASSUMPTION,
        pushback_count=1,
        escalation_level=1,
        was_evasive=True,
    )
    cls = PushbackClassification(
        answer_quality=AnswerQuality.EVASIVE, addressed_the_challenge=False
    )
    next_state = determine_next_state(state, cls)
    assert next_state.state == PushbackStateName.INJECT_CONSTRAINT
    assert next_state.was_evasive is False
    assert next_state.escalation_level == 2
    assert next_state.pushback_count == 2


def test_pushback_transition_weak_flounder_deescalate():
    # first weak
    state = PushbackStateModel(
        state=PushbackStateName.PROBE_ASSUMPTION,
        pushback_count=0,
        escalation_level=1,
        floundering_streak=0,
    )
    cls = PushbackClassification(answer_quality=AnswerQuality.WEAK, addressed_the_challenge=False)
    state2 = determine_next_state(state, cls)
    assert state2.state == PushbackStateName.INJECT_CONSTRAINT
    assert state2.escalation_level == 2
    assert state2.floundering_streak == 1

    # second weak
    state2.pushback_count = 1
    state3 = determine_next_state(state2, cls)
    assert state3.state == PushbackStateName.DE_ESCALATE
    assert state3.escalation_level == 1  # max(1, 2 - 1)
    assert state3.floundering_streak == 0
    assert state3.pushback_count == 2


def test_pushback_max_clamp():
    state = PushbackStateModel(
        state=PushbackStateName.CHALLENGE_TRADEOFF,
        pushback_count=2,  # on answering this turn, it becomes 3
        max_pushbacks=3,
        escalation_level=3,
    )
    cls = PushbackClassification(answer_quality=AnswerQuality.STRONG, addressed_the_challenge=True)
    next_state = determine_next_state(state, cls)
    assert next_state.pushback_count == 3
    assert next_state.state == PushbackStateName.CLOSE


def test_contradiction_flag():
    state = PushbackStateModel(state=PushbackStateName.PROBE_ASSUMPTION)
    cls = PushbackClassification(
        answer_quality=AnswerQuality.STRONG, addressed_the_challenge=True, contradicts_earlier=True
    )
    next_state = determine_next_state(state, cls)
    assert "contradicts earlier statements" in next_state.contradictions_found


def test_pushback_transition_open_evasive_first_enters_ladder():
    """Regression test: dodging the OPEN question must not hand OPEN back as the 'next' state.

    OPEN has no pushback prompt of its own -- it means "no pushback has started yet". Before
    this fix, an evasive answer to the very first (OPEN) question left escalation_level at 0,
    so determine_next_state returned LADDER[0] == OPEN as the next state, and the interviewer
    then tried (and failed) to load a prompt for it.
    """
    state = PushbackStateModel(state=PushbackStateName.OPEN)
    cls = PushbackClassification(
        answer_quality=AnswerQuality.EVASIVE, addressed_the_challenge=False
    )
    next_state = determine_next_state(state, cls)
    assert next_state.state == PushbackStateName.PROBE_ASSUMPTION
    assert next_state.state != PushbackStateName.OPEN
    assert next_state.was_evasive is True
    assert next_state.escalation_level == 1


def test_every_reachable_pushback_state_has_a_real_prompt_file():
    """Regression test for the exact crash seen in production: FileNotFoundError on
    'pushback_probe_assumption'. Every state determine_next_state can hand back as a "next
    state" (everything except OPEN, which is only ever a starting value) must resolve to a
    prompt file that actually exists on disk -- checked here as a hard assertion, not a spot
    check, exactly like the hidden_root_cause leak test does for Phase 6.
    """
    for state_name in PushbackStateName:
        if state_name in (PushbackStateName.OPEN, PushbackStateName.CLOSE):
            continue
        assert state_name in _PUSHBACK_PROMPT_NAMES, f"{state_name} has no mapped prompt"
        prompt = load_prompt(_PUSHBACK_PROMPT_NAMES[state_name])  # raises if the file is missing
        assert prompt.name


@pytest.mark.asyncio
async def test_product_sense_pushback_survives_full_ladder(db, provider):
    """End-to-end regression test reproducing the user's live crash: walk a Product Sense
    session through every rung of the pushback ladder via the real submit_answer() codepath
    and confirm it never raises FileNotFoundError.
    """

    def router(messages):
        text = messages[-1].content
        if "answer_quality" in text:
            return (
                '{"answer_quality": "strong", "addressed_the_challenge": true, '
                '"new_assumptions": [], "contradicts_earlier": false}'
            )
        return "Can you defend that assumption in more detail?"

    provider._router = router

    session = await create_session(
        db, provider, user_id=TEST_USER_ID, role=Role.PM, mode=Mode.PRODUCT_SENSE, target_turns=8
    )

    seen_turn_types = []
    for _ in range(6):
        res = await submit_answer(
            db,
            provider,
            session_id=session.id,
            user_id=TEST_USER_ID,
            answer_text="A reasonably thorough answer that addresses the challenge directly.",
        )
        if res.finished:
            break
        seen_turn_types.append(res.turn.turn_type)

    assert TurnType.PUSHBACK in seen_turn_types


@pytest.mark.asyncio
async def test_product_sense_pushback_survives_deescalation(db, provider):
    """Same regression, walking the WEAK/floundering path so DE_ESCALATE's prompt is exercised."""
    from app.models import SessionState

    def router(messages):
        text = messages[-1].content
        if "answer_quality" in text:
            return (
                '{"answer_quality": "weak", "addressed_the_challenge": false, '
                '"new_assumptions": [], "contradicts_earlier": false}'
            )
        return "Let's break that down together -- what's the first thing you'd check?"

    provider._router = router

    session = await create_session(
        db, provider, user_id=TEST_USER_ID, role=Role.PM, mode=Mode.PRODUCT_SENSE, target_turns=8
    )

    seen_states = []
    for _ in range(3):
        res = await submit_answer(
            db,
            provider,
            session_id=session.id,
            user_id=TEST_USER_ID,
            answer_text="I'm not sure, maybe just ship it?",
        )
        if res.finished:
            break
        state_row = db.get(SessionState, session.id)
        seen_states.append(state_row.pushback_state["state"])

    assert PushbackStateName.DE_ESCALATE.value in seen_states


@pytest.mark.asyncio
async def test_identical_pushback_not_repeated_across_consecutive_turns(db, provider):
    """Regression test (9.2.4): If LLM emits identical pushback text repeatedly,

    ask_next_product_sense intercepts duplicates and selects a distinct,
    state-appropriate alternative from the pushback move vocabulary.
    """
    from app.ai.interviewer import QAPair, ask_next_product_sense

    def router(messages):
        text = messages[-1].content
        if "answer_quality" in text:
            return (
                '{"answer_quality": "strong", "addressed_the_challenge": true, '
                '"new_assumptions": [], "contradicts_earlier": false}'
            )
        # Simulate an LLM that always returns the exact same generic pushback string
        return "Can you walk me through your reasoning on that in more detail?"

    provider._router = router

    state = InterviewState(
        session_id="test-ps-session",
        role=Role.PM,
        mode=Mode.PRODUCT_SENSE,
        target_turns=6,
        history=[
            QAPair(
                question="How would you design a smart refrigerator for a shared college dorm?",
                answer="I would start by interviewing college students to understand food sharing and theft issues.",
                turn_type=TurnType.MAIN,
            )
        ],
        pushback_state=PushbackStateModel().model_dump(mode="json"),
    )

    seen_questions = [state.history[0].question]

    # Turn 1: PROBE_ASSUMPTION
    q1, close1, next_s1 = await ask_next_product_sense(
        provider, state, state.history[-1].question, state.history[-1].answer
    )
    assert q1 is not None
    assert q1 not in seen_questions
    seen_questions.append(q1)
    state.history.append(
        QAPair(
            question=q1,
            answer="I assume theft is the biggest issue because communal fridges have frequent complaints.",
            turn_type=TurnType.PUSHBACK,
        )
    )
    state.pushback_state = next_s1

    # Turn 2: INJECT_CONSTRAINT
    q2, close2, next_s2 = await ask_next_product_sense(
        provider, state, state.history[-1].question, state.history[-1].answer
    )
    assert q2 is not None
    assert q2 not in seen_questions
    assert q2 != q1  # Must NOT repeat turn 1
    seen_questions.append(q2)
    state.history.append(
        QAPair(
            question=q2,
            answer="If we have no hardware budget, we could use a mobile app with QR code tagging.",
            turn_type=TurnType.PUSHBACK,
        )
    )
    state.pushback_state = next_s2

    # Turn 3: CHALLENGE_TRADEOFF / FORCE_PRIORITIZATION
    q3, close3, next_s3 = await ask_next_product_sense(
        provider, state, state.history[-1].question, state.history[-1].answer
    )
    assert q3 is not None
    assert q3 not in seen_questions
    assert q3 != q1 and q3 != q2  # Must NOT repeat any earlier turns
    seen_questions.append(q3)


@pytest.mark.asyncio
async def test_repeated_generic_probing_prevented_when_uncovered_dimensions_remain(db, provider):
    """Regression test (9.2.4): Verify pushback progression across states exercises

    distinct inquiry angles (assumptions -> constraints -> tradeoffs) when uncovered dimensions remain.
    """
    from app.ai.interviewer import QAPair, ask_next_product_sense

    # Return empty responses to exercise the state-specific fallback pool
    def router(messages):
        text = messages[-1].content
        if "answer_quality" in text:
            return (
                '{"answer_quality": "strong", "addressed_the_challenge": true, '
                '"new_assumptions": [], "contradicts_earlier": false}'
            )
        return ""

    provider._router = router

    state = InterviewState(
        session_id="test-dim-session",
        role=Role.AI_PM,
        mode=Mode.PRODUCT_SENSE,
        target_turns=6,
        history=[
            QAPair(
                question="Design a feature for a news app that uses AI to detect and flag clickbait headlines.",
                answer="I would build a classifier that analyzes headline sensationalism and flags suspicious articles.",
                turn_type=TurnType.MAIN,
            )
        ],
        pushback_state=PushbackStateModel().model_dump(mode="json"),
    )

    # Turn 1 pushback
    q1, _, next_s1 = await ask_next_product_sense(
        provider, state, state.history[-1].question, state.history[-1].answer
    )
    assert q1 is not None
    # Verify it targets assumptions
    assert "assumption" in q1.lower() or "validate" in q1.lower()
    state.history.append(
        QAPair(question=q1, answer="The assumption is user trust.", turn_type=TurnType.PUSHBACK)
    )
    state.pushback_state = next_s1

    # Turn 2 pushback
    q2, _, next_s2 = await ask_next_product_sense(
        provider, state, state.history[-1].question, state.history[-1].answer
    )
    assert q2 is not None
    assert q2 != q1
    # Verify it targets constraints
    assert "bandwidth" in q2.lower() or "infrastructure" in q2.lower() or "regulations" in q2.lower() or "constraint" in q2.lower()
    state.history.append(
        QAPair(question=q2, answer="We would use pre-trained embeddings.", turn_type=TurnType.PUSHBACK)
    )
    state.pushback_state = next_s2

    # Turn 3 pushback
    q3, _, next_s3 = await ask_next_product_sense(
        provider, state, state.history[-1].question, state.history[-1].answer
    )
    assert q3 is not None
    assert q3 != q1 and q3 != q2
    # Verify it targets tradeoffs
    assert "tradeoff" in q3.lower() or "friction" in q3.lower() or "compromise" in q3.lower() or "mitigate" in q3.lower()


@pytest.mark.asyncio
async def test_target_progression_after_pushback(db, provider):
    """Regression test (9.2.4): Verify that after the pushback ladder completes (CLOSE),

    session_service advances to a fresh question from the question bank with a clean closing summary.
    """
    from app.services.question_service import load_seed_bank

    load_seed_bank(db)

    def router(messages):
        text = messages[-1].content
        if "answer_quality" in text:
            return (
                '{"answer_quality": "strong", "addressed_the_challenge": true, '
                '"new_assumptions": [], "contradicts_earlier": false}'
            )
        if "pushback_close" in text or "CLOSE" in text:
            return "Thank you for detailing that approach. Let's move to the next question."
        return "Can you explain that in more detail?"

    provider._router = router

    session = await create_session(
        db, provider, user_id=TEST_USER_ID, role=Role.PM, mode=Mode.PRODUCT_SENSE, target_turns=6
    )

    turns = []
    for turn_idx in range(4):
        res = await submit_answer(
            db,
            provider,
            session_id=session.id,
            user_id=TEST_USER_ID,
            answer_text=f"Structured response {turn_idx} addressing the user problem and tradeoffs.",
        )
        if res.finished:
            break
        turns.append(res.turn)

    # 3 pushback turns + 1 main turn
    assert len(turns) >= 4
    pushback_turns = [t for t in turns if t.turn_type == TurnType.PUSHBACK]
    main_turns = [t for t in turns if t.turn_type == TurnType.MAIN]

    assert len(pushback_turns) == 3
    assert len(main_turns) == 1

    # Ensure all pushback turns are distinct
    pushback_texts = [t.question_text for t in pushback_turns]
    assert len(set(pushback_texts)) == 3

    # Main turn after pushback should have closing summary prepended to a new question
    post_pushback_main = main_turns[0]
    assert post_pushback_main.question_text not in pushback_texts
    assert "\n\n" in post_pushback_main.question_text


@pytest.mark.asyncio
async def test_legitimate_follow_up_reuse_only_when_no_better_alternative_exists(db, provider):
    """Regression test (9.2.4): If all fallback alternatives are artificially exhausted,

    the system safely falls back to a valid question without crashing or raising exceptions.
    """
    from app.ai.interviewer import (
        _PUSHBACK_FALLBACKS,
        QAPair,
        ask_next_product_sense,
    )

    def router(messages):
        text = messages[-1].content
        if "answer_quality" in text:
            return (
                '{"answer_quality": "strong", "addressed_the_challenge": true, '
                '"new_assumptions": [], "contradicts_earlier": false}'
            )
        # Empty text forces fallback selection
        return ""

    provider._router = router

    # Exhaust the entire fallback pool in history
    all_fallback_questions = [
        q for fallbacks in _PUSHBACK_FALLBACKS.values() for q in fallbacks
    ]
    exhausted_history = [
        QAPair(question=q, answer="Candidate answer", turn_type=TurnType.PUSHBACK)
        for q in all_fallback_questions
    ]

    state = InterviewState(
        session_id="test-exhausted-session",
        role=Role.PM,
        mode=Mode.PRODUCT_SENSE,
        target_turns=8,
        history=exhausted_history,
        pushback_state=PushbackStateModel().model_dump(mode="json"),
    )

    # Calling ask_next_product_sense must succeed and return a valid question without error
    q, _, next_s = await ask_next_product_sense(
        provider, state, state.history[-1].question, state.history[-1].answer or ""
    )
    assert q is not None
    assert len(q) > 10
    assert next_s is not None

