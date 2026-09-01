from enum import StrEnum

from pydantic import BaseModel, Field


class PushbackStateName(StrEnum):
    OPEN = "OPEN"
    PROBE_ASSUMPTION = "PROBE_ASSUMPTION"
    INJECT_CONSTRAINT = "INJECT_CONSTRAINT"
    CHALLENGE_TRADEOFF = "CHALLENGE_TRADEOFF"
    FORCE_PRIORITIZATION = "FORCE_PRIORITIZATION"
    DE_ESCALATE = "DE_ESCALATE"
    CLOSE = "CLOSE"


class PushbackStateModel(BaseModel):
    state: PushbackStateName = PushbackStateName.OPEN
    pushback_count: int = 0
    max_pushbacks: int = 3
    assumptions_challenged: list[str] = Field(default_factory=list)
    constraints_introduced: list[str] = Field(default_factory=list)
    contradictions_found: list[str] = Field(default_factory=list)
    floundering_streak: int = 0
    escalation_level: int = 0
    was_evasive: bool = False


class AnswerQuality(StrEnum):
    STRONG = "strong"
    ADEQUATE = "adequate"
    WEAK = "weak"
    EVASIVE = "evasive"


class PushbackClassification(BaseModel):
    answer_quality: AnswerQuality
    addressed_the_challenge: bool
    new_assumptions: list[str] = Field(default_factory=list)
    contradicts_earlier: bool = False


LADDER = [
    PushbackStateName.OPEN,
    PushbackStateName.PROBE_ASSUMPTION,
    PushbackStateName.INJECT_CONSTRAINT,
    PushbackStateName.CHALLENGE_TRADEOFF,
    PushbackStateName.FORCE_PRIORITIZATION,
    PushbackStateName.CLOSE,
]


def determine_next_state(
    state: PushbackStateModel, classification: PushbackClassification
) -> PushbackStateModel:
    next_state = state.model_copy(deep=True)

    if state.state != PushbackStateName.OPEN:
        next_state.pushback_count += 1

    if classification.contradicts_earlier:
        next_state.contradictions_found.append("contradicts earlier statements")

    if next_state.pushback_count >= next_state.max_pushbacks:
        next_state.state = PushbackStateName.CLOSE
        return next_state

    if classification.answer_quality in (AnswerQuality.STRONG, AnswerQuality.ADEQUATE):
        next_state.floundering_streak = 0
        next_state.was_evasive = False
        next_state.escalation_level = min(next_state.escalation_level + 1, len(LADDER) - 2)
        next_state.state = LADDER[next_state.escalation_level]

    elif classification.answer_quality == AnswerQuality.WEAK:
        next_state.was_evasive = False
        next_state.floundering_streak += 1
        if next_state.floundering_streak >= 2:
            next_state.state = PushbackStateName.DE_ESCALATE
            next_state.escalation_level = max(1, next_state.escalation_level - 1)
            next_state.floundering_streak = 0
        else:
            next_state.escalation_level = min(next_state.escalation_level + 1, len(LADDER) - 2)
            next_state.state = LADDER[next_state.escalation_level]

    elif classification.answer_quality == AnswerQuality.EVASIVE:
        next_state.floundering_streak = 0
        if not next_state.was_evasive:
            next_state.was_evasive = True
            if state.state == PushbackStateName.OPEN:
                # OPEN is "no pushback has happened yet", not a rung on the ladder -- it has no
                # prompt of its own. Dodging the opening question still has to enter the ladder,
                # the same way a weak or strong answer would.
                next_state.escalation_level = min(next_state.escalation_level + 1, len(LADDER) - 2)
            next_state.state = LADDER[next_state.escalation_level]
        else:
            next_state.was_evasive = False
            next_state.escalation_level = min(next_state.escalation_level + 1, len(LADDER) - 2)
            next_state.state = LADDER[next_state.escalation_level]

    return next_state
