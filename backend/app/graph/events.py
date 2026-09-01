"""Shared event emission helper for LangGraph interview-turn graph nodes.

Preserves event types, payloads, ordering, and callback behavior from
TurnController._emit_event. The SSE adapter consumes these events
identically — no public SSE contract change.
"""

from __future__ import annotations

from collections.abc import Callable

from app.schemas.internal_events import InternalEvent


def emit_event(
    event_callback: Callable[[InternalEvent], None] | None,
    event: InternalEvent,
) -> None:
    """Emit an internal event if a callback is registered.

    When no callback is set (REST endpoint), this is a no-op.
    When set (SSE endpoint), the callback translates to public SSE events.
    Identical semantics to TurnController._emit_event.
    """
    if event_callback is not None:
        event_callback(event)
