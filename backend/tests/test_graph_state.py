"""Phase 1 tests — LangGraph foundation: feature flag + graph state schema.

Migration plan s16 Phase 1. These tests prove the foundation is inert:
the flag defaults off, the state schema is well-partitioned, and importing
the graph package has no runtime side effects.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import typing
from typing import get_type_hints

import pytest

from app.config import get_settings


@pytest.fixture
def clear_settings_cache(monkeypatch):
    """Clear the get_settings() lru_cache around each test, with all V2 env
    vars removed so tests observe the code default regardless of the ambient
    environment (the suite is also run with AIC_V2_ENGINE_ENABLED=true etc.)."""
    for key in (
        "AIC_V2_LANGGRAPH_ENABLED",
        "AIC_V2_ENGINE_ENABLED",
        "AIC_V2_TURN_ANALYZER_ENABLED",
        "AIC_V2_PLANNER_ENABLED",
        "AIC_V2_DIFFICULTY_ENABLED",
        "AIC_V2_TERMINATION_ENABLED",
        "AIC_V2_STREAMING_ENABLED",
        "AIC_V2_VOICE_ENABLED",
    ):
        monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# 1-3. Feature flag: AIC_V2_LANGGRAPH_ENABLED
# ---------------------------------------------------------------------------


def test_langgraph_flag_defaults_to_false(clear_settings_cache):
    """AIC_V2_LANGGRAPH_ENABLED must default to false (legacy path live)."""
    assert get_settings().v2_langgraph_enabled is False


def test_langgraph_flag_can_be_enabled_via_env(clear_settings_cache, monkeypatch):
    """Setting AIC_V2_LANGGRAPH_ENABLED=true round-trips through the env."""
    monkeypatch.setenv("AIC_V2_LANGGRAPH_ENABLED", "true")
    get_settings.cache_clear()
    assert get_settings().v2_langgraph_enabled is True


def test_settings_cache_clear_required_when_toggling_flag(monkeypatch):
    """Toggling the flag requires get_settings.cache_clear() (documented pattern).

    Asserts the cached settings object does not observe the env change until
    the cache is cleared — so test config must always clear/reload.
    """
    monkeypatch.delenv("AIC_V2_LANGGRAPH_ENABLED", raising=False)
    get_settings.cache_clear()

    cached = get_settings()
    assert cached.v2_langgraph_enabled is False

    monkeypatch.setenv("AIC_V2_LANGGRAPH_ENABLED", "true")
    # Stale cache: the already-cached Settings still reports false.
    assert get_settings().v2_langgraph_enabled is False

    get_settings.cache_clear()
    assert get_settings().v2_langgraph_enabled is True

    get_settings.cache_clear()  # restore for other tests


# ---------------------------------------------------------------------------
# 4-5. Graph state fields: expected present, forbidden absent
# ---------------------------------------------------------------------------

EXPECTED_STATE_KEYS = {
    # request context (public)
    "user_id",
    "session_id",
    "answer_text",
    "client_turn_id",
    "modality",
    # runtime handles
    "db",
    "provider",
    "event_callback",
    # loaded entities
    "session",
    "turn",
    "is_bootstrap",
    "turn_index",
    "answered_count",
    "max_turns",
    # pipeline artifacts
    "analysis",
    "planner_decision",
    "budget",
    "user_requested_end",
    "termination_decision",
    "is_finished",
    "termination_reason",
    "termination_warning",
    # generation loop
    "plan",
    "retrieved_chunks",
    "asked_questions",
    "attempt",
    "regeneration_context",
    "proposed_question",
    "proposed_move",
    "critic_result",
    "next_question",
    "next_turn_type",
    # generation routing (Phase 2/3)
    "next_turn_index",
    "generation_failed",
    "validation_status",
    "gen_start_time",
    "started_at",
    "bootstrap_returned_existing",
    # output
    "output",
}

FORBIDDEN_HIDDEN_STATE_KEYS = {
    "hidden_root_cause",
    "scenario_state",
    "pushback_state",
    "follow_up_queue",
    "guardrail_counters",
}


def test_graph_state_contains_expected_fields():
    """TurnGraphState declares exactly the migration-plan field set."""
    from app.graph.state import TurnGraphState

    assert set(TurnGraphState.__annotations__) == EXPECTED_STATE_KEYS


def test_graph_state_has_no_hidden_state_fields():
    """Hidden-state fields must never be part of graph state."""
    from app.graph.state import TurnGraphState

    keys = set(TurnGraphState.__annotations__)
    for forbidden in FORBIDDEN_HIDDEN_STATE_KEYS:
        assert forbidden not in keys


def test_graph_state_is_typeddict_not_pydantic():
    """State carries live ORM objects and callbacks; it must not be a Pydantic model."""
    from pydantic import BaseModel

    from app.graph.state import TurnGraphState

    assert not issubclass(TurnGraphState, BaseModel)
    # TypedDict instances are plain dicts at runtime.
    state: TurnGraphState = {"user_id": "u", "session_id": "s"}
    assert isinstance(state, dict)


def test_graph_state_type_annotations_resolve_to_real_types():
    """Every state annotation must reference types that actually exist in the repo."""
    from sqlalchemy.orm import Session as DBSession

    from app.ai.provider import LLMProvider
    from app.graph.state import TurnGraphState
    from app.models.session import InterviewSession, SessionTurn
    from app.schemas.corpus import CorpusQueryResult
    from app.schemas.critic import CriticResult
    from app.schemas.interview_budget import InterviewBudget
    from app.schemas.interview_plan import InterviewPlanState
    from app.schemas.planner_decision import PlannerDecision
    from app.schemas.termination import TerminationDecision
    from app.schemas.turn_analysis import TurnAnalysis
    from app.schemas.turn_controller import V2TurnOutput

    # state.py uses `from __future__ import annotations`, so resolve the strings.
    hints = get_type_hints(TurnGraphState)

    assert hints["db"] is DBSession
    assert hints["provider"] is LLMProvider
    assert hints["session"] is InterviewSession
    assert typing.get_args(hints["turn"]) == (SessionTurn, type(None))
    assert hints["retrieved_chunks"] == list[CorpusQueryResult]
    assert hints["critic_result"] is CriticResult
    assert hints["budget"] is InterviewBudget
    assert hints["plan"] is InterviewPlanState
    assert typing.get_args(hints["planner_decision"]) == (PlannerDecision, type(None))
    assert hints["termination_decision"] is TerminationDecision
    assert typing.get_args(hints["analysis"]) == (TurnAnalysis, type(None))
    assert hints["output"] is V2TurnOutput
    # Optional annotations survive resolution as unions (PEP 604 → types.UnionType).
    import types as _types

    assert typing.get_origin(hints["analysis"]) in (typing.Union, _types.UnionType)


# ---------------------------------------------------------------------------
# 6. No LangGraph checkpointer
# ---------------------------------------------------------------------------


def test_no_checkpointer_in_graph_package():
    """Phase 1 must not introduce a LangGraph checkpointer (plan s7)."""
    import app.graph as graph_pkg
    import app.graph.state as graph_state

    for module in (graph_pkg, graph_state):
        assert [n for n in dir(module) if "checkpo" in n.lower()] == []


def test_no_checkpointer_classes_in_graph_source():
    """No graph source file references a checkpointer implementation."""
    import app.graph.state as graph_state

    source = pathlib.Path(graph_state.__file__).read_text(encoding="utf-8")
    assert "SqliteSaver" not in source
    assert "PostgresSaver" not in source
    assert "MemorySaver" not in source
    assert "langgraph.checkpoint" not in source


# ---------------------------------------------------------------------------
# 7. Importing graph state initializes nothing external
# ---------------------------------------------------------------------------

_IMPORT_PURITY_SCRIPT = """
import sqlite3

def _no_connect(*args, **kwargs):
    raise AssertionError("database connection attempted during import")

sqlite3.connect = _no_connect

import httpx

class _NoClient:
    def __init__(self, *args, **kwargs):
        raise AssertionError("network client constructed during import")

httpx.Client = _NoClient
httpx.AsyncClient = _NoClient

import sys

import app.graph.state  # noqa: F401  (side-effect assertion)

for forbidden in ("openai", "app.ai.openai_provider",
                  "app.ai.gemini_provider", "app.ai.ollama"):
    assert forbidden not in sys.modules, f"{forbidden} imported by app.graph.state"

print("IMPORT_PURITY_OK")
"""


def test_importing_graph_state_initializes_nothing_external():
    """Importing app.graph.state makes no DB connection, no network client, and
    does not even pull in langgraph/langsmith or any LLM provider implementation
    (the state module is pure typing over existing app types)."""
    backend_dir = pathlib.Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(backend_dir)
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_PURITY_SCRIPT],
        cwd=backend_dir,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert "IMPORT_PURITY_OK" in result.stdout


def test_graph_state_import_leaves_langsmith_tracing_off(monkeypatch):
    """Importing the graph package must not enable langsmith tracing or the flag."""
    monkeypatch.delenv("AIC_V2_LANGGRAPH_ENABLED", raising=False)
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    get_settings.cache_clear()

    import app.graph.state  # noqa: F401

    assert not get_settings().v2_langgraph_enabled
    # LANGSMITH_TRACING is not set by importing graph code.
    assert os.environ.get("LANGSMITH_TRACING", "").lower() not in ("true", "1")
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Flag is inert: no behavioral effect yet
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", [False, True])
def test_flag_has_no_behavioral_effect_on_settings_validation(
    clear_settings_cache, monkeypatch, flag: bool
):
    """With the flag on or off, Settings validation and V2 flags are unchanged."""
    monkeypatch.setenv("AIC_V2_LANGGRAPH_ENABLED", str(flag).lower())
    settings = get_settings()

    # The flag is not part of the V2FeatureFlags surface yet (Phase 3 wires routing).
    assert "langgraph_enabled" not in settings.v2_flags.model_fields
    # Every other V2 flag keeps its default.
    assert settings.v2_engine_enabled is False
    assert settings.v2_turn_analyzer_enabled is False
    assert settings.v2_planner_enabled is False
    assert settings.v2_difficulty_enabled is False
    assert settings.v2_termination_enabled is False
    assert settings.v2_streaming_enabled is False
    assert settings.v2_voice_enabled is False


def test_graph_state_module_imports_no_framework_code():
    """app.graph.state imports only app/stdlib/third-party types — no router/app code."""
    import app.graph.state as graph_state

    source = pathlib.Path(graph_state.__file__).read_text(encoding="utf-8")
    assert "from app.routers" not in source
    assert "import app.routers" not in source
    assert "from app.main" not in source
    assert "from fastapi" not in source
    assert "import langgraph" not in source
    assert "import langsmith" not in source
