"""SSE Adapter — translates internal TurnController events to SSE format.

Phase 3.0.4: SSE transport layer. Does NOT import evaluator modules,
FastAPI classes, or contain interview business logic.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime

from app.schemas.internal_events import (
    ErrorEvent as InternalErrorEvent,
)
from app.schemas.internal_events import (
    FallbackEvent as InternalFallbackEvent,
)
from app.schemas.internal_events import (
    GenerationCompleteEvent as InternalGenerationCompleteEvent,
)
from app.schemas.internal_events import (
    GenerationFailedEvent as InternalGenerationFailedEvent,
)
from app.schemas.internal_events import (
    GenerationStartedEvent as InternalGenerationStartedEvent,
)
from app.schemas.internal_events import (
    GenerationValidatingEvent as InternalGenerationValidatingEvent,
)
from app.schemas.internal_events import (
    InternalEvent,
)
from app.schemas.internal_events import (
    TerminationFinalEvent as InternalTerminationFinalEvent,
)
from app.schemas.internal_events import (
    TerminationWarningEvent as InternalTerminationWarningEvent,
)
from app.schemas.internal_events import (
    TurnCompletedEvent as InternalTurnCompletedEvent,
)
from app.schemas.internal_events import (
    TurnProcessingEvent as InternalTurnProcessingEvent,
)
from app.schemas.internal_events import (
    TurnStartedEvent as InternalTurnStartedEvent,
)

logger = logging.getLogger(__name__)

# Heartbeat interval in seconds (prevents idle connection timeouts)
HEARTBEAT_INTERVAL_S: float = 15.0

# Default timeout for waiting on events
EVENT_TIMEOUT_S: float = 120.0


def _sse_format(event_type: str, data: dict, sequence: int) -> str:
    """Format a dict as an SSE message with event type and sequence.

    Format:
      event: {event_type}
      id: {sequence}
      data: {json}

    Returns the formatted string (caller adds the trailing \\n\\n).
    """
    payload = {
        "event": event_type,
        "session_id": data.get("session_id", ""),
        "sequence": sequence,
        "timestamp": datetime.now(UTC).isoformat(),
        **data,
    }
    return f"event: {event_type}\nid: {sequence}\ndata: {json.dumps(payload)}\n\n"


class SSEAdapter:
    """Translates internal TurnController events to public SSE event strings.

    Usage:
        adapter = SSEAdapter(session_id="...")
        # Pass adapter.emit to TurnController as event_callback
        # Then iterate adapter.stream() to get SSE-formatted strings
    """

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self._queue: asyncio.Queue[InternalEvent | None] = asyncio.Queue()
        self._sequence: int = 0
        self._started_at: float = time.perf_counter()
        self._closed = False

    def emit(self, event: InternalEvent) -> None:
        """Callback for TurnController to emit internal events.

        This is passed as event_callback to orchestrate_turn().
        Thread-safe via asyncio.Queue.
        """
        if not self._closed:
            try:
                self._queue.put_nowait(event)
            except asyncio.QueueFull:
                logger.warning("SSE event queue full, dropping event %s", event.event_type)

    def close(self) -> None:
        """Signal the end of the event stream."""
        if not self._closed:
            self._closed = True
            try:
                self._queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def _translate_event(self, event: InternalEvent) -> str | None:
        """Translate a single internal event to an SSE-formatted string.

        Returns None if the event should not be exposed to the candidate.
        Only candidate-safe information is included in the output.
        """
        seq = self._next_sequence()
        sid = self._session_id

        if isinstance(event, InternalTurnStartedEvent):
            return _sse_format("turn.started", {
                "session_id": sid,
                "turn_index": event.turn_index,
                "turn_type": "main",
            }, seq)

        if isinstance(event, InternalTurnProcessingEvent):
            return _sse_format("status", {
                "session_id": sid,
                "status": event.status,
                "message": event.message,
                "progress": event.progress,
            }, seq)

        if isinstance(event, InternalGenerationStartedEvent):
            return _sse_format("question.generating", {
                "session_id": sid,
                "turn_index": event.turn_index,
            }, seq)

        if isinstance(event, InternalGenerationValidatingEvent):
            return _sse_format("question.validating", {
                "session_id": sid,
                "turn_index": event.turn_index,
                "attempt": event.attempt,
                "status": "validating",
            }, seq)

        if isinstance(event, InternalGenerationCompleteEvent):
            return _sse_format("question.complete", {
                "session_id": sid,
                "turn_index": event.turn_index,
                "question_text": event.question_text,
                "turn_type": event.turn_type,
                "targets_dimension": event.targets_dimension,
                "generation_latency_ms": event.generation_latency_ms,
                "critic_latency_ms": event.critic_latency_ms,
                "was_regenerated": event.was_regenerated,
                "regeneration_attempts": event.regeneration_attempts,
            }, seq)

        if isinstance(event, InternalGenerationFailedEvent):
            # Generation failed — don't expose internal error details
            return _sse_format("status", {
                "session_id": sid,
                "status": "regenerating",
                "message": "Refining question...",
                "progress": 0.6,
            }, seq)

        if isinstance(event, InternalFallbackEvent):
            return _sse_format("question.fallback", {
                "session_id": sid,
                "turn_index": event.turn_index,
                "question_text": event.question_text,
                "fallback_reason": event.fallback_reason,
                "target_dimension": event.target_dimension if hasattr(event, 'target_dimension') else None,
            }, seq)

        if isinstance(event, InternalTerminationWarningEvent):
            return _sse_format("termination.warning", {
                "session_id": sid,
                "reason": event.reason,
                "estimated_turns_remaining": event.estimated_turns_remaining,
                "message": event.message,
            }, seq)

        if isinstance(event, InternalTerminationFinalEvent):
            return _sse_format("termination.final", {
                "session_id": sid,
                "reason": event.reason,
                "final_turn_index": event.final_turn_index,
                "total_turns": event.total_turns,
                "termination_summary": event.termination_summary,
            }, seq)

        if isinstance(event, InternalTurnCompletedEvent):
            return _sse_format("turn.completed", {
                "session_id": sid,
                "turn_index": event.turn_index,
                "turn_type": event.turn_type,
                "question_text": event.question_text,
                "answer_text": event.answer_text,
            }, seq)

        if isinstance(event, InternalErrorEvent):
            return _sse_format("error", {
                "session_id": sid,
                "error_code": event.error_code,
                "message": event.message,
                "recoverable": event.recoverable,
            }, seq)

        # Unknown event — log and skip (never expose internals)
        logger.debug("Unknown internal event type: %s", event.event_type)
        return None

    async def stream(self) -> AsyncIterator[str]:
        """Async generator that yields SSE-formatted strings.

        Yields heartbeat events periodically to prevent idle timeouts.
        Terminates when close() is called or after a timeout.
        """
        while True:
            try:
                event = await asyncio.wait_for(
                    self._queue.get(), timeout=HEARTBEAT_INTERVAL_S
                )
            except TimeoutError:
                # No event within heartbeat interval — emit heartbeat
                yield _sse_format("heartbeat", {
                    "session_id": self._session_id,
                    "session_status": "processing",
                }, self._next_sequence())
                continue

            if event is None:
                # Stream closed
                break

            sse_str = self._translate_event(event)
            if sse_str is not None:
                yield sse_str

        # Final heartbeat on clean close
        yield _sse_format("heartbeat", {
            "session_id": self._session_id,
            "session_status": "closed",
        }, self._next_sequence())
