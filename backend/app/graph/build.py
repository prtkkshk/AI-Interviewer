"""Build and compile the LangGraph interview-turn StateGraph.

One graph per turn (not per session). The graph is compiled once at module
import and invoked per request with per-request state (DB session, provider,
callback). No checkpointer.

Design rules:
- Nodes are thin adapters over existing services.
- Deterministic nodes stay deterministic.
- The retry loop is a graph cycle bounded at 3 attempts.
- Hidden root cause is fetched inside validate_question only.
- Never add parallel branches sharing the ORM db session.

recursion_limit=25 is passed defensively in invoke config.
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, StateGraph

from app.graph.nodes import (
    analyze_answer,
    apply_coverage,
    bootstrap_generate,
    bootstrap_persist,
    build_generation_context,
    check_termination,
    fallback_question,
    finalize_termination,
    generate_question,
    load_validate_session,
    persist_next_question,
    persist_turn,
    plan_next,
    record_fingerprint,
    resolve_turn,
    update_budget,
    update_difficulty,
    validate_question,
)
from app.graph.state import TurnGraphState

# -----------------------------------------------------------------------
# Conditional edge routers
# -----------------------------------------------------------------------


def route_after_session_load(
    state: TurnGraphState,
) -> Literal["bootstrap", "normal"]:
    """Route to bootstrap or normal turn after session validation."""
    if state.get("is_bootstrap", False):
        return "bootstrap"
    return "normal"


def route_after_termination(
    state: TurnGraphState,
) -> Literal["terminate", "continue"]:
    """Route to termination or generation after termination check."""
    if state.get("is_finished", False):
        return "terminate"
    return "continue"


def route_after_validation(
    state: TurnGraphState,
) -> Literal["pass", "retry", "fallback"]:
    """Route after question validation: pass / retry / fallback.

    Retry only when attempt < 3. Attempt is bounded at build_compile
    level by the graph structure itself.
    """
    validation_status = state.get("validation_status", "fallback")
    generation_failed = state.get("generation_failed", False)

    if generation_failed:
        return "fallback"

    if validation_status == "pass":
        return "pass"
    elif validation_status == "regenerate" and state.get("attempt", 1) < 3:
        return "retry"
    else:
        return "fallback"


def route_after_generation(
    state: TurnGraphState,
) -> Literal["validate", "fallback"]:
    """Route after question generation: validate or fallback on generation failure."""
    if state.get("generation_failed", False):
        return "fallback"
    return "validate"


# -----------------------------------------------------------------------
# Node increments for retry cycle
# -----------------------------------------------------------------------


async def increment_attempt(state: TurnGraphState) -> dict:
    """Increment attempt counter and set up regeneration context for retry."""
    from app.ai.dynamic_interviewer import REGENERATION_CONTEXT_TEMPLATE

    attempt = state.get("attempt", 1)
    critic_result = state.get("critic_result")
    proposed_question = state.get("proposed_question", "")

    regeneration_context = ""
    if critic_result is not None:
        regeneration_context = REGENERATION_CONTEXT_TEMPLATE.format(
            question_text=proposed_question,
            objection=critic_result.objection,
        )

    return {
        "attempt": attempt + 1,
        "regeneration_context": regeneration_context,
        "generation_failed": False,
    }


# -----------------------------------------------------------------------
# Graph builder
# -----------------------------------------------------------------------


def build_interview_graph() -> StateGraph:
    """Build the interview-turn StateGraph.

    Returns the compiled graph ready for invocation.
    """
    graph = StateGraph(TurnGraphState)

    # --- Add all nodes ---
    graph.add_node("load_validate_session", load_validate_session)
    graph.add_node("bootstrap_generate", bootstrap_generate)
    graph.add_node("bootstrap_persist", bootstrap_persist)
    graph.add_node("resolve_turn", resolve_turn)
    graph.add_node("analyze_answer", analyze_answer)
    graph.add_node("apply_coverage", apply_coverage)
    graph.add_node("update_difficulty", update_difficulty)
    graph.add_node("update_budget", update_budget)
    graph.add_node("plan_next", plan_next)
    graph.add_node("check_termination", check_termination)
    graph.add_node("finalize_termination", finalize_termination)
    graph.add_node("build_generation_context", build_generation_context)
    graph.add_node("generate_question", generate_question)
    graph.add_node("validate_question", validate_question)
    graph.add_node("increment_attempt", increment_attempt)
    graph.add_node("record_fingerprint", record_fingerprint)
    graph.add_node("fallback_question", fallback_question)
    graph.add_node("persist_next_question", persist_next_question)
    graph.add_node("persist_turn", persist_turn)

    # --- Entry point ---
    graph.set_entry_point("load_validate_session")

    # --- Conditional: load_validate_session → bootstrap | normal ---
    graph.add_conditional_edges(
        "load_validate_session",
        route_after_session_load,
        {
            "bootstrap": "bootstrap_generate",
            "normal": "resolve_turn",
        },
    )

    # --- Bootstrap path ---
    graph.add_edge("bootstrap_generate", "bootstrap_persist")
    graph.add_edge("bootstrap_persist", END)

    # --- Normal turn: resolve → analyze → coverage → difficulty → budget → plan → termination ---
    graph.add_edge("resolve_turn", "analyze_answer")
    graph.add_edge("analyze_answer", "apply_coverage")
    graph.add_edge("apply_coverage", "update_difficulty")
    graph.add_edge("update_difficulty", "update_budget")
    graph.add_edge("update_budget", "plan_next")
    graph.add_edge("plan_next", "check_termination")

    # --- Conditional: check_termination → terminate | continue ---
    graph.add_conditional_edges(
        "check_termination",
        route_after_termination,
        {
            "terminate": "finalize_termination",
            "continue": "build_generation_context",
        },
    )

    # --- Termination path ---
    graph.add_edge("finalize_termination", "persist_turn")
    graph.add_edge("persist_turn", END)

    # --- Generation path: build_context → generate → conditional ---
    graph.add_edge("build_generation_context", "generate_question")
    graph.add_conditional_edges(
        "generate_question",
        route_after_generation,
        {
            "validate": "validate_question",
            "fallback": "fallback_question",
        },
    )

    # --- Validation routing ---
    graph.add_conditional_edges(
        "validate_question",
        route_after_validation,
        {
            "pass": "record_fingerprint",
            "retry": "increment_attempt",
            "fallback": "fallback_question",
        },
    )

    # --- Retry cycle: increment → generate (bounded at 3 attempts) ---
    graph.add_edge("increment_attempt", "generate_question")

    # --- After pass or fallback → persist → END ---
    graph.add_edge("record_fingerprint", "persist_next_question")
    graph.add_edge("fallback_question", "persist_next_question")
    graph.add_edge("persist_next_question", "persist_turn")
    graph.add_edge("persist_turn", END)

    return graph


# Compiled graph — import once, invoke per request.
# Graph nodes run sequentially; never add parallel branches sharing ORM db.
InterviewGraph = build_interview_graph().compile()
