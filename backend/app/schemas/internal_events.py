"""Internal events for the SSE transport layer.

These events are emitted by TurnController and consumed by the SSE adapter.
They are always candidate-safe: no TurnAnalysis, PlannerDecision, CriticResult,
hidden root cause, or evaluator state is ever included.

The SSE adapter translates these into the public SSE event schema.
TurnController is independent of HTTP/SSE — it emits these events via an
optional callback and never imports FastAPI or SSE classes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class InternalEventType(str, Enum):
    """Lifecycle events emitted during turn processing."""

    # Turn lifecycle
    TURN_STARTED = "turn_started"
    TURN_PROCESSING = "turn_processing"

    # Generation lifecycle
    GENERATION_STARTED = "generation_started"
    GENERATION_VALIDATING = "generation_validating"
    GENERATION_COMPLETE = "generation_complete"
    GENERATION_FAILED = "generation_failed"

    # Token streaming (internal only — adapter decides when to expose)
    GENERATION_TOKEN = "generation_token"

    # Fallback
    FALLBACK = "fallback"

    # Termination
    TERMINATION_WARNING = "termination_warning"
    TERMINATION_FINAL = "termination_final"

    # Session lifecycle (Phase 6.2)
    SESSION_PAUSED = "session_paused"
    SESSION_RESUMED = "session_resumed"
    SESSION_ENDED = "session_ended"

    # Error
    ERROR = "error"

    # Completion
    TURN_COMPLETED = "turn_completed"


@dataclass
class InternalEvent:
    """Base internal event."""

    event_type: InternalEventType
    session_id: str
    turn_index: int


@dataclass
class TurnStartedEvent(InternalEvent):
    """Turn processing has started."""

    event_type: InternalEventType = field(
        default=InternalEventType.TURN_STARTED, init=False
    )


@dataclass
class TurnProcessingEvent(InternalEvent):
    """Turn is being processed (status update)."""

    event_type: InternalEventType = field(
        default=InternalEventType.TURN_PROCESSING, init=False
    )
    status: str = ""
    message: str = ""
    progress: float = 0.0


@dataclass
class GenerationStartedEvent(InternalEvent):
    """Question generation has started."""

    event_type: InternalEventType = field(
        default=InternalEventType.GENERATION_STARTED, init=False
    )


@dataclass
class GenerationValidatingEvent(InternalEvent):
    """Question is being validated by Critic."""

    event_type: InternalEventType = field(
        default=InternalEventType.GENERATION_VALIDATING, init=False
    )
    attempt: int = 1
    proposed_question: str = ""


@dataclass
class GenerationCompleteEvent(InternalEvent):
    """Question generation completed and passed validation."""

    event_type: InternalEventType = field(
        default=InternalEventType.GENERATION_COMPLETE, init=False
    )
    question_text: str = ""
    turn_type: str = "main"
    targets_dimension: str = "general"
    generation_latency_ms: int = 0
    critic_latency_ms: int = 0
    was_regenerated: bool = False
    regeneration_attempts: int = 0


@dataclass
class GenerationFailedEvent(InternalEvent):
    """Question generation failed."""

    event_type: InternalEventType = field(
        default=InternalEventType.GENERATION_FAILED, init=False
    )


@dataclass
class GenerationTokenEvent(InternalEvent):
    """A token from streaming generation (internal only)."""

    event_type: InternalEventType = field(
        default=InternalEventType.GENERATION_TOKEN, init=False
    )
    token: str = ""
    accumulated_text: str = ""


@dataclass
class FallbackEvent(InternalEvent):
    """Fallback to seed bank question."""

    event_type: InternalEventType = field(
        default=InternalEventType.FALLBACK, init=False
    )
    question_text: str = ""
    fallback_reason: str = ""
    target_dimension: str | None = None


@dataclass
class TerminationWarningEvent(InternalEvent):
    """Session may terminate soon."""

    event_type: InternalEventType = field(
        default=InternalEventType.TERMINATION_WARNING, init=False
    )
    reason: str = ""
    message: str = ""
    estimated_turns_remaining: int = 0


@dataclass
class TerminationFinalEvent(InternalEvent):
    """Session has been terminated."""

    event_type: InternalEventType = field(
        default=InternalEventType.TERMINATION_FINAL, init=False
    )
    reason: str = ""
    final_turn_index: int = 0
    total_turns: int = 0
    termination_summary: str = ""


@dataclass
class ErrorEvent(InternalEvent):
    """An error occurred."""

    event_type: InternalEventType = field(
        default=InternalEventType.ERROR, init=False
    )
    error_code: str = "internal_error"
    message: str = "An error occurred"
    recoverable: bool = True


@dataclass
class TurnCompletedEvent(InternalEvent):
    """Turn fully completed."""

    event_type: InternalEventType = field(
        default=InternalEventType.TURN_COMPLETED, init=False
    )
    question_text: str = ""
    answer_text: str = ""
    turn_type: str = "main"


@dataclass
class SessionPausedEvent(InternalEvent):
    """Session has been paused."""

    event_type: InternalEventType = field(
        default=InternalEventType.SESSION_PAUSED, init=False
    )
    reason: str = ""
    paused_at: str = ""


@dataclass
class SessionResumedEvent(InternalEvent):
    """Session has been resumed."""

    event_type: InternalEventType = field(
        default=InternalEventType.SESSION_RESUMED, init=False
    )
    resumed_at: str = ""


@dataclass
class SessionEndedEvent(InternalEvent):
    """Session has been ended (candidate-initiated early termination)."""

    event_type: InternalEventType = field(
        default=InternalEventType.SESSION_ENDED, init=False
    )
    reason: str = ""
    ended_at: str = ""
    termination_summary: str = ""
