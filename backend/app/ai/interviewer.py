"""The interviewer side of the split.

``InterviewState`` is the hidden-state container. It is imported ONLY by interviewer-side
modules (this file, and later pushback.py / scenario_engine.py). ``app/ai/evaluator.py`` must
never import it -- tests/test_architecture.py enforces that by AST inspection
(design.md s5.1).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, instrumented_call
from app.ai.pushback import (
    AnswerQuality,
    PushbackClassification,
    PushbackStateModel,
    PushbackStateName,
    determine_next_state,
)
from app.ai.sanitize import UNTRUSTED_DATA_RULE, wrap_untrusted
from app.config import TEMPERATURE_INTERVIEWER
from app.models.enums import Mode, Role, TurnType

ROLE_LABELS: dict[str, str] = {
    Role.PM: "Product Manager",
    Role.AI_PM: "AI Product Manager",
}

# The ladder's enum names don't map 1:1 onto the prompt filenames (PROBE_ASSUMPTION vs.
# pushback_probe.md, DE_ESCALATE vs. pushback_deescalate.md, ...), so the lookup has to be
# explicit rather than derived by lowercasing the state name -- naive lowercasing crashed every
# non-CLOSE pushback turn with FileNotFoundError. CLOSE is handled separately below.
_PUSHBACK_PROMPT_NAMES: dict[PushbackStateName, str] = {
    PushbackStateName.PROBE_ASSUMPTION: "pushback_probe",
    PushbackStateName.INJECT_CONSTRAINT: "pushback_constraint",
    PushbackStateName.CHALLENGE_TRADEOFF: "pushback_tradeoff",
    PushbackStateName.FORCE_PRIORITIZATION: "pushback_prioritize",
    PushbackStateName.DE_ESCALATE: "pushback_deescalate",
}

# Rich, curated fallback pool per pushback state ensuring variety and progression
_PUSHBACK_FALLBACKS: dict[PushbackStateName, list[str]] = {
    PushbackStateName.PROBE_ASSUMPTION: [
        "What is the key assumption about user behavior that your approach relies on, and how would you validate it?",
        "What technical or operational assumption does this solution depend on, and what if it proves false?",
        "What assumptions are you making about user adoption, and how would you test them with a lightweight experiment?",
    ],
    PushbackStateName.INJECT_CONSTRAINT: [
        "Suppose engineering bandwidth is cut in half this quarter—how would you adapt your proposal to deliver value?",
        "If you were restricted to building this without any new backend infrastructure, what would your minimal version look like?",
        "Imagine privacy regulations prevent you from collecting that user data—how does that change your product design?",
    ],
    PushbackStateName.CHALLENGE_TRADEOFF: [
        "What is the biggest tradeoff you are making between user friction and solution effectiveness here?",
        "By optimizing for this outcome, what secondary metric or user cohort might suffer, and how do you mitigate that?",
        "What are the primary tradeoffs in your design between speed of implementation and long-term maintainability?",
    ],
    PushbackStateName.FORCE_PRIORITIZATION: [
        "If you can only ship one core capability for the initial release, which feature do you prioritize and what gets cut?",
        "Between speed to market and feature completeness, which do you prioritize here and what is your cut criterion?",
        "If you had to reduce scope by 50% before launch, which specific components would you defer to v2?",
    ],
    PushbackStateName.DE_ESCALATE: [
        "Let's step back: what is the single most important user segment and pain point we should focus on first?",
        "To simplify the problem, how would you break this down into the core user goal versus nice-to-have features?",
        "Let's focus on the essentials: what is the one key metric that defines success for this initiative?",
    ],
}

# An answer shorter than this is treated as thin and earns a follow-up probe. Deliberately a
# blunt heuristic: on a 3B CPU model, spending a whole extra call to *decide* whether to probe
# costs more than it is worth (design.md s3).
THIN_ANSWER_WORDS = 45


def _format_profile(profile: dict[str, Any] | None) -> str:
    if not profile:
        return ""
    return f"Candidate Profile Claims:\n{json.dumps(profile, indent=2)}\n"


@dataclass
class QAPair:
    question: str
    answer: str | None
    turn_type: str


@dataclass
class InterviewState:
    """Everything the interviewer knows. Hidden from the evaluator by construction."""

    session_id: str
    role: str
    mode: str
    target_turns: int
    history: list[QAPair] = field(default_factory=list)
    candidate_profile: dict[str, Any] | None = None
    # Phase 5 / Phase 6 populate these; declared here so the shape is stable from day one.
    pushback_state: dict[str, Any] = field(default_factory=dict)
    scenario_state: dict[str, Any] = field(default_factory=dict)
    follow_up_queue: list[str] = field(default_factory=list)
    follow_up_used: bool = False
    guardrail_flags: list[dict[str, Any]] = field(default_factory=list)

    @property
    def role_label(self) -> str:
        return ROLE_LABELS.get(self.role, "Product Manager")

    @property
    def answered_count(self) -> int:
        return sum(1 for turn in self.history if turn.answer)


@dataclass(slots=True)
class NextTurn:
    question_text: str
    turn_type: str
    question_id: str | None = None


def is_thin(answer: str | None) -> bool:
    return not answer or len(answer.split()) < THIN_ANSWER_WORDS


async def generate_follow_up(
    provider: LLMProvider,
    state: InterviewState,
    question: str,
    answer: str,
) -> str | None:
    """One call, one job: a single short probe on the weakest part of the answer."""
    if state.mode not in (Mode.STANDARD, Mode.BEHAVIORAL):
        # Defensive guard: Product Sense routes through ask_next_product_sense,
        # Metrics routes through ScenarioEngine — neither should reach here.
        raise ValueError(
            f"generate_follow_up called for mode {state.mode!r}, "
            f"which has its own follow-up routing. This is a logic error."
        )

    prompt_name = (
        "interviewer_behavioral" if state.mode == Mode.BEHAVIORAL else "interviewer_standard"
    )
    prompt = load_prompt(prompt_name)
    system = prompt.render(
        role_label=state.role_label,
        untrusted_data_rule=UNTRUSTED_DATA_RULE,
        profile_context=_format_profile(state.candidate_profile),
        question=question,
        answer_block=wrap_untrusted(answer, source="candidate_answer"),
    )

    response = await instrumented_call(
        provider,
        prompt.name,
        prompt.version,
        [Message(role="user", content=system)],
        temperature=prompt.temperature or TEMPERATURE_INTERVIEWER,
        max_tokens=120,
    )
    text = response.text.strip()
    if "NO_FOLLOW_UP" in text:
        return None
    cleaned = _clean_question(text)
    asked_questions = {t.question.strip().lower() for t in state.history if t.question}
    if cleaned.strip().lower() in asked_questions:
        return None
    return cleaned


def _clean_question(text: str, fallback: str | None = None) -> str:
    """Small models like to add preamble and quote marks. Strip both, keep one question."""
    cleaned = text.strip().strip('"').strip()
    for prefix in (
        "Follow-up:",
        "Follow up:",
        "Question:",
        "Interviewer:",
        "Interviewer Question:",
    ):
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix) :].strip()
    # Keep only the first question if the model emitted several.
    if cleaned.count("?") > 1:
        cleaned = cleaned.split("?")[0].strip() + "?"
    words = cleaned.split()
    if len(words) > 60:
        cleaned = " ".join(words[:60]).rstrip(",.;:") + "?"
    if cleaned:
        return cleaned
    return fallback or "Can you walk me through your reasoning on that in more detail?"


def _clean_close_summary(text: str, fallback: str | None = None) -> str:
    """Clean the closing summary text for pushback close transitions."""
    cleaned = text.strip().strip('"').strip()
    for prefix in ("Summary:", "Closing:", "Interviewer:", "Wrap-up:"):
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix) :].strip()
    # Remove trailing question marks if any were mistakenly emitted
    if "?" in cleaned:
        cleaned = cleaned.split("?")[0].strip()
    words = cleaned.split()
    if len(words) > 60:
        cleaned = " ".join(words[:60]).rstrip(",.;:") + "."
    if cleaned:
        return cleaned
    return fallback or "Thank you for walking through those details. Let's move on to the next question."


def turn_type_for(is_follow_up: bool) -> str:
    return TurnType.FOLLOW_UP if is_follow_up else TurnType.MAIN


async def ask_next_product_sense(
    provider: LLMProvider,
    state: InterviewState,
    answered_turn_q: str,
    answered_turn_a: str,
) -> tuple[str | None, str | None, dict]:
    """
    Returns (pushback_question_text, close_summary, next_pushback_state_dict).
    If pushback_question_text is returned, we stay in PUSHBACK.
    If close_summary is returned, we transition to CLOSE, emit the summary,
    and the caller should append the next MAIN question.
    """
    p_state = PushbackStateModel(**state.pushback_state)

    # 1. Classify
    prompt_cls = load_prompt("pushback_classify")
    system_cls = prompt_cls.render(
        untrusted_data_rule=UNTRUSTED_DATA_RULE,
        question=answered_turn_q,
        answer_block=wrap_untrusted(answered_turn_a, source="candidate_answer"),
    )

    try:
        resp = await instrumented_call(
            provider,
            prompt_cls.name,
            prompt_cls.version,
            [Message(role="user", content=system_cls)],
            temperature=prompt_cls.temperature or 0.0,
            json_schema=PushbackClassification,
        )
        classification = PushbackClassification.model_validate_json(resp.text)
    except Exception:
        # Fallback if parsing fails even after repair
        classification = PushbackClassification(
            answer_quality=AnswerQuality.ADEQUATE,
            addressed_the_challenge=True,
            new_assumptions=[],
            contradicts_earlier=False,
        )

    if classification.contradicts_earlier:
        state.guardrail_flags.append(
            {
                "type": "contradiction",
                "severity": "info",
                "shown_to_user": True,
                "detail": {"reason": "Classifier detected a contradiction during pushback"},
            }
        )

    # 2. Transition
    next_p_state = determine_next_state(p_state, classification)

    # 3. Generate Next Prompt
    if next_p_state.state == PushbackStateName.CLOSE:
        prompt = load_prompt("pushback_close")
    else:
        prompt_name = _PUSHBACK_PROMPT_NAMES.get(next_p_state.state)
        if prompt_name is None:
            # OPEN has no pushback prompt of its own -- determine_next_state must never hand
            # it back as a "next" state once a question is in flight. Fail loudly instead of
            # guessing a filename.
            raise ValueError(f"No pushback prompt is mapped for state {next_p_state.state!r}")
        prompt = load_prompt(prompt_name)

    history_str = ""
    for t in state.history:
        history_str += f"Interviewer: {t.question}\nCandidate: {t.answer or ''}\n\n"

    system = prompt.render(
        role_label=state.role_label,
        untrusted_data_rule=UNTRUSTED_DATA_RULE,
        history=history_str,
        answer_block=wrap_untrusted(answered_turn_a, source="candidate_answer"),
    )

    resp = await instrumented_call(
        provider,
        prompt.name,
        prompt.version,
        [Message(role="user", content=system)],
        temperature=prompt.temperature or TEMPERATURE_INTERVIEWER,
        max_tokens=150,
    )

    if next_p_state.state == PushbackStateName.CLOSE:
        close_text = _clean_close_summary(resp.text)
        return None, close_text, PushbackStateModel().model_dump(mode="json")

    # State-aware question selection with deduplication
    asked_questions = {t.question.strip().lower() for t in state.history if t.question}
    state_fallbacks = _PUSHBACK_FALLBACKS.get(next_p_state.state, [])
    default_fallback = next(
        (q for q in state_fallbacks if q.strip().lower() not in asked_questions),
        (
            state_fallbacks[0]
            if state_fallbacks
            else "Can you walk me through your reasoning on that in more detail?"
        ),
    )

    text = _clean_question(resp.text, fallback=default_fallback)

    # If the model generated text that was already asked, select an unused alternative
    if text.strip().lower() in asked_questions:
        unused_alt = next(
            (q for q in state_fallbacks if q.strip().lower() not in asked_questions),
            None,
        )
        if unused_alt:
            text = unused_alt
        else:
            # Check other states' fallback pools before repeating
            for _other_state, other_fallbacks in _PUSHBACK_FALLBACKS.items():
                unused_other = next(
                    (q for q in other_fallbacks if q.strip().lower() not in asked_questions),
                    None,
                )
                if unused_other:
                    text = unused_other
                    break

    return text, None, next_p_state.model_dump(mode="json")
