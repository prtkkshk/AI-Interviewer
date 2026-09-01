"""LangGraph interview-turn orchestration package.

Builds and exports the compiled interview graph. The graph is an
orchestration replacement for TurnController — it does not change business
logic, persistence, or the public API.

As of Phase 6 (cutover), this is the default production path when
``AIC_V2_LANGGRAPH_ENABLED=true`` (the default in .env.example).
The legacy ``TurnController`` remains available for rollback by setting
``AIC_V2_LANGGRAPH_ENABLED=false``.
"""

from app.graph.build import InterviewGraph

__all__ = ["InterviewGraph"]
