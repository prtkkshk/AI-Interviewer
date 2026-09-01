"""V2 SSE / Delivery Event Contracts.

Typed representations for the V2 stream lifecycle.
These extend the existing REST API patterns for future SSE support.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class EventType(StrEnum):
    """SSE event types for V2 stream lifecycle."""

    # Status & lifecycle
    STATUS = "status"
    SESSION_STARTED = "session.started"
    SESSION_COMPLETED = "session.completed"
    SESSION_TERMINATED = "session.terminated"

    # Turn lifecycle
    TURN_STARTED = "turn.started"
    TURN_TRANSCRIPT = "turn.transcript"
    TURN_COMPLETED = "turn.completed"

    # Question generation
    QUESTION_GENERATING = "question.generating"
    QUESTION_VALIDATING = "question.validating"
    QUESTION_TOKEN = "question.token"
    QUESTION_COMPLETE = "question.complete"
    QUESTION_FALLBACK = "question.fallback"

    # Termination warnings
    TERMINATION_WARNING = "termination.warning"
    TERMINATION_FINAL = "termination.final"

    # Errors & control
    ERROR = "error"
    HEARTBEAT = "heartbeat"
    COST_UPDATE = "cost.update"


class SSEEventBase(BaseModel):
    """Base class for all SSE events."""

    model_config = ConfigDict(extra="ignore")

    event_type: str
    session_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    sequence: int = 0


class StatusEvent(SSEEventBase):
    """General status update."""

    event_type: Literal[EventType.STATUS] = EventType.STATUS
    status: str
    message: str | None = None
    progress: float | None = None  # 0.0 to 1.0


class SessionStartedEvent(SSEEventBase):
    """Session has been created and first question is ready."""

    event_type: Literal[EventType.SESSION_STARTED] = EventType.SESSION_STARTED
    role: str
    mode: str
    target_turns: int
    first_question: str
    first_question_id: str | None = None
    first_turn_type: str = "main"


class TurnTranscriptEvent(SSEEventBase):
    """A turn has been added to the transcript (question or answer)."""

    event_type: Literal[EventType.TURN_TRANSCRIPT] = EventType.TURN_TRANSCRIPT
    turn_id: str
    turn_index: int
    turn_type: str
    question_text: str | None = None
    answer_text: str | None = None
    asked_at: str | None = None
    answered_at: str | None = None


class TurnCompletedEvent(SSEEventBase):
    """A turn is fully completed (question asked, answer received)."""

    event_type: Literal[EventType.TURN_COMPLETED] = EventType.TURN_COMPLETED
    turn_id: str
    turn_index: int
    turn_type: str
    question_text: str
    answer_text: str
    duration_seconds: float


class QuestionGeneratingEvent(SSEEventBase):
    """Question generation has started."""

    event_type: Literal[EventType.QUESTION_GENERATING] = EventType.QUESTION_GENERATING
    turn_index: int
    target_dimension: str | None = None
    move_type: str | None = None


class QuestionValidatingEvent(SSEEventBase):
    """Question is being validated by critic."""

    event_type: Literal[EventType.QUESTION_VALIDATING] = EventType.QUESTION_VALIDATING
    turn_index: int
    attempt: int = 1
    proposed_question: str


class QuestionTokenEvent(SSEEventBase):
    """A single token from streaming question generation."""

    event_type: Literal[EventType.QUESTION_TOKEN] = EventType.QUESTION_TOKEN
    token: str
    turn_index: int
    accumulated_text: str


class QuestionCompleteEvent(SSEEventBase):
    """Question generation completed and passed validation."""

    event_type: Literal[EventType.QUESTION_COMPLETE] = EventType.QUESTION_COMPLETE
    turn_index: int
    question_text: str
    move_type: str
    targets_dimension: str
    generation_latency_ms: int
    critic_latency_ms: int | None = None
    was_regenerated: bool = False
    regeneration_attempts: int = 0


class QuestionFallbackEvent(SSEEventBase):
    """Question generation fell back to seed bank."""

    event_type: Literal[EventType.QUESTION_FALLBACK] = EventType.QUESTION_FALLBACK
    turn_index: int
    question_text: str
    fallback_reason: str
    target_dimension: str | None = None


class TerminationWarningEvent(SSEEventBase):
    """Warning that session may terminate soon."""

    event_type: Literal[EventType.TERMINATION_WARNING] = EventType.TERMINATION_WARNING
    reason: str
    estimated_turns_remaining: int
    estimated_minutes_remaining: float
    message: str


class TerminationFinalEvent(SSEEventBase):
    """Session has been terminated."""

    event_type: Literal[EventType.TERMINATION_FINAL] = EventType.TERMINATION_FINAL
    reason: str
    final_turn_index: int
    total_turns: int
    total_duration_minutes: float
    termination_summary: str


class ErrorEvent(SSEEventBase):
    """An error occurred."""

    event_type: Literal[EventType.ERROR] = EventType.ERROR
    error_code: str
    message: str
    recoverable: bool = True
    retry_after_seconds: int | None = None


class HeartbeatEvent(SSEEventBase):
    """Keep-alive heartbeat."""

    event_type: Literal[EventType.HEARTBEAT] = EventType.HEARTBEAT
    session_status: str


class CostUpdateEvent(SSEEventBase):
    """Session cost has been updated."""

    event_type: Literal[EventType.COST_UPDATE] = EventType.COST_UPDATE
    total_cost_usd: float
    turn_cost_usd: float
    cost_cap_usd: float
    cost_cap_percentage: float


# Union type for all SSE events
SSEEvent = (
    StatusEvent
    | SessionStartedEvent
    | TurnTranscriptEvent
    | TurnCompletedEvent
    | QuestionGeneratingEvent
    | QuestionValidatingEvent
    | QuestionTokenEvent
    | QuestionCompleteEvent
    | QuestionFallbackEvent
    | TerminationWarningEvent
    | TerminationFinalEvent
    | ErrorEvent
    | HeartbeatEvent
    | CostUpdateEvent
)


# Helper functions for event creation
def create_status_event(
    session_id: str,
    status: str,
    message: str | None = None,
    progress: float | None = None,
    sequence: int = 0,
) -> StatusEvent:
    return StatusEvent(
        session_id=session_id,
        status=status,
        message=message,
        progress=progress,
        sequence=sequence,
    )


def create_turn_transcript_event(
    session_id: str,
    turn_id: str,
    turn_index: int,
    turn_type: str,
    question_text: str | None = None,
    answer_text: str | None = None,
    sequence: int = 0,
) -> TurnTranscriptEvent:
    return TurnTranscriptEvent(
        session_id=session_id,
        turn_id=turn_id,
        turn_index=turn_index,
        turn_type=turn_type,
        question_text=question_text,
        answer_text=answer_text,
        sequence=sequence,
    )


def create_question_token_event(
    session_id: str,
    token: str,
    turn_index: int,
    accumulated_text: str,
    sequence: int = 0,
) -> QuestionTokenEvent:
    return QuestionTokenEvent(
        session_id=session_id,
        token=token,
        turn_index=turn_index,
        accumulated_text=accumulated_text,
        sequence=sequence,
    )


def create_question_complete_event(
    session_id: str,
    turn_index: int,
    question_text: str,
    move_type: str,
    targets_dimension: str,
    generation_latency_ms: int,
    critic_latency_ms: int | None = None,
    was_regenerated: bool = False,
    regeneration_attempts: int = 0,
    sequence: int = 0,
) -> QuestionCompleteEvent:
    return QuestionCompleteEvent(
        session_id=session_id,
        turn_index=turn_index,
        question_text=question_text,
        move_type=move_type,
        targets_dimension=targets_dimension,
        generation_latency_ms=generation_latency_ms,
        critic_latency_ms=critic_latency_ms,
        was_regenerated=was_regenerated,
        regeneration_attempts=regeneration_attempts,
        sequence=sequence,
    )


def create_error_event(
    session_id: str,
    error_code: str,
    message: str,
    recoverable: bool = True,
    retry_after_seconds: int | None = None,
    sequence: int = 0,
) -> ErrorEvent:
    return ErrorEvent(
        session_id=session_id,
        error_code=error_code,
        message=message,
        recoverable=recoverable,
        retry_after_seconds=retry_after_seconds,
        sequence=sequence,
    )


# --- REST API Response Types (for non-SSE fallback) ---


class TurnDeliveryResponse(BaseModel):
    """REST response for turn delivery (non-streaming fallback)."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    turn: dict[str, Any]  # TurnOut
    finished: bool
    events: list[SSEEvent] = Field(default_factory=list)  # Replay events if needed
    next_turn: dict[str, Any] | None = None


class GenerationProgressResponse(BaseModel):
    """Progress response during question generation."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    turn_index: int
    stage: Literal["generating", "validating", "complete", "fallback"]
    progress: float  # 0.0 to 1.0
    partial_question: str | None = None
    estimated_remaining_ms: int | None = None
