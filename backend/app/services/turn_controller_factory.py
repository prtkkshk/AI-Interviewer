"""Factory for selecting the turn controller implementation.

Checks the ``AIC_V2_LANGGRAPH_ENABLED`` feature flag to decide whether to
use the legacy ``TurnController`` or the new ``LangGraphTurnController``.

Usage in routers::

    from app.services.turn_controller_factory import make_turn_controller
    controller = make_turn_controller(db=db, provider=provider)
    output = await controller.orchestrate_turn(...)
"""

from __future__ import annotations

from sqlalchemy.orm import Session as DBSession

from app.ai.provider import LLMProvider


def make_turn_controller(db: DBSession, provider: LLMProvider):  # type: ignore[no-untyped-def]
    """Create the appropriate turn controller based on the feature flag.

    Returns either the legacy ``TurnController`` (default) or the
    ``LangGraphTurnController`` when ``AIC_V2_LANGGRAPH_ENABLED=true``.

    The caller does not need to know which implementation is used —
    both expose the identical ``orchestrate_turn`` interface.
    """
    from app.config import get_settings

    settings = get_settings()
    if settings.v2_langgraph_enabled:
        from app.graph.controller import LangGraphTurnController

        return LangGraphTurnController(db=db, provider=provider)

    from app.services.turn_controller import TurnController

    return TurnController(db=db, provider=provider)
