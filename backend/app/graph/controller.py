"""Drop-in replacement for TurnController using the LangGraph interview graph.

This adapter matches ``TurnController``'s public interface exactly — same
constructor, same ``orchestrate_turn`` signature, same return type. Behind the
``AIC_V2_LANGGRAPH_ENABLED`` flag, the factory swaps this in transparently.

The compiled graph is imported once at module level; each invocation builds
fresh per-request state from the method arguments.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from sqlalchemy.orm import Session as DBSession

from app.ai.provider import LLMProvider, active_session_id
from app.config import get_settings
from app.graph.build import InterviewGraph
from app.graph.observability import build_invoke_metadata
from app.graph.state import TurnGraphState
from app.models.session import InterviewSession
from app.schemas.internal_events import InternalEvent
from app.schemas.turn_controller import V2TurnOutput

# Recursion limit passed to the compiled graph invoke config.
# The retry cycle is bounded at 3 attempts; 25 gives comfortable headroom
# for all node executions plus the cycle.
_GRAPH_RECURSION_LIMIT = 25


class LangGraphTurnController:
    """Drop-in replacement for TurnController with an identical public surface.

    Wraps the compiled LangGraph interview graph. Same constructor,
    same ``orchestrate_turn`` signature, same return type. The graph nodes
    are thin adapters over the same services TurnController calls — no
    business logic is reimplemented.
    """

    def __init__(self, db: DBSession, provider: LLMProvider) -> None:
        self._db = db
        self._provider = provider

    async def orchestrate_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        answer_text: str,
        client_turn_id: str | None = None,
        modality: str = "text",
        event_callback: Callable[[InternalEvent], None] | None = None,
    ) -> V2TurnOutput:
        """Execute the full V2 turn lifecycle via the LangGraph interview graph.

        Delegates entirely to the compiled graph. The graph nodes handle
        session loading, validation, analysis, planning, generation,
        persistence, and output assembly — identical to TurnController.
        """
        started_at = time.perf_counter()

        # Build initial graph state from method arguments.
        state: TurnGraphState = {
            "user_id": user_id,
            "session_id": session_id,
            "answer_text": answer_text,
            "client_turn_id": client_turn_id,
            "modality": modality,
            "db": self._db,
            "provider": self._provider,
            "event_callback": event_callback,
            "started_at": started_at,
            "gen_start_time": started_at,
        }

        # Build LangSmith metadata for this turn invocation.
        # Load session once here for metadata (node will re-read from DB,
        # but this is cheap and avoids modifying the node interface).
        role = ""
        depth = ""
        mode = state.get("modality", "text")
        try:
            _meta_session = self._db.query(InterviewSession).filter_by(
                id=session_id, user_id=user_id
            ).first()
            if _meta_session is not None:
                role = _meta_session.role or ""
                depth = _meta_session.depth or ""
                mode = _meta_session.mode or mode
        except Exception:  # noqa: BLE001
            pass  # metadata is best-effort; don't fail the turn

        metadata = build_invoke_metadata(
            session_id=session_id,
            user_id=user_id,
            mode=mode,
            role=role,
            depth=depth,
            model_profile=get_settings().model_profile,
        )

        token = active_session_id.set(session_id)
        try:
            # Invoke the compiled graph.  The graph is stateless between
            # invocations (no checkpointer), so this is safe to call
            # concurrently with the same compiled instance.
            # config.metadata attaches LangSmith run metadata (session/turn correlation).
            result = await InterviewGraph.ainvoke(
                state,  # type: ignore[arg-type]
                config={
                    "recursion_limit": _GRAPH_RECURSION_LIMIT,
                    "metadata": metadata,
                },
            )

            return result["output"]
        finally:
            active_session_id.reset(token)
