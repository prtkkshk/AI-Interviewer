"""LangSmith observability helpers for the interview-turn graph.

Provides:
- ``metadata_only_node``: wraps a graph node so LangSmith records name/latency/
  status but never inputs or outputs (prevents PII leakage).
- ``build_invoke_metadata``: attaches session/turn metadata to graph runs.
- ``filter_state_for_trace`` / ``filter_llm_call_inputs`` /
  ``filter_evaluation_inputs``: ``process_inputs`` callbacks that redact
  sensitive data before it reaches LangSmith.

Installed langsmith (0.4.x) uses ``process_inputs(inputs: dict[str, Any])`` and
``process_outputs(output: Any)`` callbacks. Tracing is enabled via
``LANGSMITH_TRACING=true`` (or ``LANGSMITH_TRACING_V2=true``).
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Keys that must never appear in a traced state snapshot.
# ---------------------------------------------------------------------------

_FORBIDDEN_STATE_KEYS: frozenset[str] = frozenset({
    # Runtime handles (non-serializable, not safe for any external system)
    "db",
    "provider",
    "event_callback",
    # Internal entity references (contain free-text PII / hidden state)
    "session",
    "turn",
    "analysis",
    "planner_decision",
    "budget",
    "termination_decision",
    # Generation internals (contain proposed questions, critic details)
    "plan",
    "retrieved_chunks",
    "asked_questions",
    "critic_result",
    # Candidate text (untrusted input — PII)
    "answer_text",
    # Large / sensitive output
    "output",
})


def filter_state_for_trace(state: dict[str, Any]) -> dict[str, Any]:
    """Return only safe, serializable scalar metadata from a graph state dict.

    Used as a ``process_inputs`` callback for ``@traceable``-decorated nodes
    when full state must never reach LangSmith.
    """
    if not isinstance(state, dict):
        return {}
    if "state" in state and isinstance(state["state"], dict):
        state = state["state"]
    safe_keys = {
        "session_id",
        "user_id",
        "turn_index",
        "attempt",
        "is_bootstrap",
        "is_finished",
        "next_turn_type",
        "generation_failed",
        "validation_status",
        "modality",
    }
    return {k: v for k, v in state.items() if k in safe_keys and isinstance(v, (str, int, float, bool, type(None)))}


def _noop_filter(output: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Suppress all outputs from a LangSmith run."""
    return {}


def _termination_output_filter(output: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Redact check_termination output to decision summary only."""
    if not isinstance(output, dict):
        return {}
    return {
        "is_finished": output.get("is_finished"),
        "termination_reason": output.get("termination_reason"),
        "termination_warning": output.get("termination_warning"),
    }


# ---------------------------------------------------------------------------
# Node wrapper — redacts inputs/outputs for sensitive graph nodes.
# ---------------------------------------------------------------------------

def metadata_only_node(name: str) -> Callable:
    """Wrap a graph node so LangSmith records name/latency/status, never inputs.

    Uses ``process_inputs`` and ``process_outputs`` (langsmith 0.4.x API)
    instead of ``hide_inputs`` / ``hide_outputs`` which do not exist in
    the installed version.

    The wrapper adds a ``_is_metadata_only_node`` marker so redaction
    tests can identify wrapped nodes.
    """
    try:
        from langsmith import traceable
    except ImportError:
        # langsmith not installed — return the node function unchanged.
        def passthrough(fn: Callable) -> Callable:
            return fn
        return passthrough

    def decorator(fn: Callable) -> Callable:
        def _make_process_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
            state_dict = inputs.get("state", inputs) if isinstance(inputs, dict) else {}
            if not isinstance(state_dict, dict):
                return {}
            return filter_state_for_trace(state_dict)

        @traceable(
            name=name,
            run_type="chain",
            metadata={"node": name, "tracing_mode": "metadata_only"},
            process_inputs=_make_process_inputs,
            process_outputs=_noop_filter,
        )  # type: ignore[call-overload]
        @functools.wraps(fn)
        async def wrapper(state: Any, **kwargs: Any) -> Any:
            return await fn(state, **kwargs)

        wrapper._is_metadata_only_node = True
        return wrapper

    return decorator


def termination_only_node(name: str) -> Callable:
    """Wrap check_termination: redact inputs, record only decision summary output."""
    try:
        from langsmith import traceable
    except ImportError:  # pragma: no cover
        def passthrough(fn: Callable) -> Callable:
            return fn
        return passthrough

    def decorator(fn: Callable) -> Callable:
        def _make_process_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
            state_dict = inputs.get("state", inputs) if isinstance(inputs, dict) else {}
            if not isinstance(state_dict, dict):
                return {}
            return filter_state_for_trace(state_dict)

        @traceable(
            name=name,
            run_type="chain",
            metadata={"node": name, "tracing_mode": "termination_summary"},
            process_inputs=_make_process_inputs,
            process_outputs=_termination_output_filter,
        )
        @functools.wraps(fn)
        async def wrapper(state: Any, **kwargs: Any) -> Any:
            return await fn(state, **kwargs)

        wrapper._is_metadata_only_node = True  # type: ignore[attr-defined]
        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Metadata builder for graph invoke config.
# ---------------------------------------------------------------------------

def build_invoke_metadata(
    *,
    session_id: str,
    user_id: str,
    mode: str,
    role: str,
    depth: str,
    model_profile: str,
    langgraph_enabled: bool = True,
) -> dict[str, Any]:
    """Build LangSmith run metadata for a graph invocation.

    Includes ``user_id`` for DB correlation — if stricter privacy is
    required, hash it (open question, master plan §19.2).
    """
    return {
        "session_id": session_id,
        "user_id": user_id,
        "mode": mode,
        "role": role,
        "depth": depth,
        "model_profile": model_profile,
        "langgraph_enabled": langgraph_enabled,
    }


# ---------------------------------------------------------------------------
# process_inputs callbacks for @traceable on instrumented_call and
# run_evaluation_pipeline.
# ---------------------------------------------------------------------------

def filter_llm_call_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Redact LLM call inputs: never send message content to LangSmith.

    Records prompt metadata and parameters but not prompt bodies or messages.
    Accepts single ``inputs: dict[str, Any]`` SDK signature.
    """
    if not isinstance(inputs, dict):
        return {}
    return {
        "prompt_name": inputs.get("prompt_name"),
        "prompt_version": inputs.get("prompt_version"),
        "model": inputs.get("model", "unknown"),
        "temperature": inputs.get("temperature"),
        "max_tokens": inputs.get("max_tokens"),
        "has_json_schema": inputs.get("json_schema") is not None,
    }


def filter_evaluation_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Redact evaluation pipeline inputs: never send DB session or provider."""
    if not isinstance(inputs, dict):
        return {}
    return {
        "session_id": inputs.get("session_id"),
        "seed": inputs.get("seed"),
    }

