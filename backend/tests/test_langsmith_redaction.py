"""Tests for LangSmith redaction and privacy (Phase 4, master plan §14).

Asserts that:
1. Sensitive data (hidden root cause, scenario state, profile snapshot, secrets)
   never appears in traced payloads.
2. metadata_only_node correctly filters state inputs.
3. filter_llm_call_inputs redacts message content.
4. filter_evaluation_inputs redacts DB session and provider.
5. build_invoke_metadata produces safe metadata.
6. No API key / secret values appear in any traced payload.
"""

from __future__ import annotations

import os

import pytest

# ---------------------------------------------------------------------------
# Ensure tracing is off for non-network tests
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _ensure_tracing_off() -> None:
    """Ensure LangSmith tracing is off for all tests in this module."""
    os.environ.pop("LANGSMITH_TRACING_V2", None)
    os.environ.pop("LANGSMITH_TRACING", None)
    yield


# ---------------------------------------------------------------------------
# Test 1: metadata_only_node filters state inputs
# ---------------------------------------------------------------------------

class TestMetadataOnlyNode:
    """metadata_only_node correctly filters state dict inputs."""

    def test_filter_state_for_trace_removes_sensitive_keys(self):
        """filter_state_for_trace removes DB, provider, PII, and hidden state."""
        from app.graph.observability import filter_state_for_trace

        state = {
            "session_id": "test-session-123",
            "user_id": "user-456",
            "turn_index": 3,
            "attempt": 1,
            "is_bootstrap": False,
            # Sensitive — should be removed
            "db": "fake_db_session",
            "provider": "fake_provider",
            "event_callback": lambda x: None,
            "session": "fake_orm_session",
            "turn": "fake_turn",
            "analysis": "fake_analysis",
            "answer_text": "My personal resume says...",
            "output": "V2TurnOutput(...)",
            "plan": {"coverage": {"structure": {"status": "probed_weak"}}},
            "retrieved_chunks": ["chunk1", "chunk2"],
            "critic_result": "CriticResult(...)",
        }

        result = filter_state_for_trace(state)

        # Safe keys present
        assert result["session_id"] == "test-session-123"
        assert result["user_id"] == "user-456"
        assert result["turn_index"] == 3
        assert result["attempt"] == 1
        assert result["is_bootstrap"] is False

        # Sensitive keys removed
        assert "db" not in result
        assert "provider" not in result
        assert "event_callback" not in result
        assert "session" not in result
        assert "turn" not in result
        assert "analysis" not in result
        assert "answer_text" not in result
        assert "output" not in result
        assert "plan" not in result
        assert "retrieved_chunks" not in result
        assert "critic_result" not in result

    def test_filter_state_only_includes_safe_scalar_types(self):
        """filter_state_for_trace only includes str, int, float, bool, None values."""
        from app.graph.observability import filter_state_for_trace

        state = {
            "session_id": "test",
            "turn_index": 3,
            "list_value": [1, 2, 3],  # not scalar
            "dict_value": {"key": "val"},  # not scalar
        }

        result = filter_state_for_trace(state)
        assert result["session_id"] == "test"
        assert result["turn_index"] == 3
        assert "list_value" not in result
        assert "dict_value" not in result

    def test_metadata_only_node_has_marker(self):
        """metadata_only_node wraps function has _is_metadata_only_node marker."""
        from app.graph.observability import metadata_only_node

        @metadata_only_node("test_node")
        async def my_node(state):
            return state

        assert getattr(my_node, "_is_metadata_only_node", False) is True

    def test_metadata_only_node_preserves_function_name(self):
        """metadata_only_node preserves the original function name via functools.wraps."""
        from app.graph.observability import metadata_only_node

        @metadata_only_node("test_node")
        async def my_custom_node(state):
            return state

        assert my_custom_node.__name__ == "my_custom_node"

    async def test_metadata_only_node_passes_through_correctly(self):
        """metadata_only_node does not alter the function's return value."""
        from app.graph.observability import metadata_only_node

        @metadata_only_node("test_node")
        async def my_node(state):
            return {"result": "ok", "session_id": state.get("session_id")}

        result = await my_node({"session_id": "test-123"})
        assert result == {"result": "ok", "session_id": "test-123"}


# ---------------------------------------------------------------------------
# Test 2: termination_only_node output filter
# ---------------------------------------------------------------------------

class TestTerminationOnlyNode:
    """termination_only_node records only decision summary."""

    def test_termination_output_filter(self):
        """_termination_output_filter returns only is_finished, reason, warning."""
        from app.graph.observability import _termination_output_filter

        output = {
            "termination_decision": "some_big_object",
            "is_finished": True,
            "termination_reason": "cost_cap",
            "termination_warning": "Approaching budget limit",
            "budget": {"elapsed_turns": 5},  # sensitive
        }

        result = _termination_output_filter(output)
        assert result == {
            "is_finished": True,
            "termination_reason": "cost_cap",
            "termination_warning": "Approaching budget limit",
        }
        assert "termination_decision" not in result
        assert "budget" not in result

    def test_termination_output_filter_non_dict(self):
        """_termination_output_filter handles non-dict input gracefully."""
        from app.graph.observability import _termination_output_filter

        assert _termination_output_filter(None) == {}
        assert _termination_output_filter("string") == {}
        assert _termination_output_filter(42) == {}

    def test_termination_only_node_has_marker(self):
        """termination_only_node wraps function has _is_metadata_only_node marker."""
        from app.graph.observability import termination_only_node

        @termination_only_node("check_termination")
        async def my_node(state):
            return state

        assert getattr(my_node, "_is_metadata_only_node", False) is True


# ---------------------------------------------------------------------------
# Test 3: LLM call input filter
# ---------------------------------------------------------------------------

class TestLLMCallFilter:
    """filter_llm_call_inputs and _filter_llm_inputs redact message content."""

    def test_filters_messages_and_keeps_metadata(self):
        """filter_llm_call_inputs removes message bodies, keeps prompt metadata."""
        from app.graph.observability import filter_llm_call_inputs

        inputs = {
            "provider": "fake",
            "prompt_name": "question_generation",
            "prompt_version": 3,
            "messages": [{"role": "user", "content": "SECRET RESUME CONTENT"}],
            "temperature": 0.7,
            "max_tokens": 500,
            "json_schema": {"type": "object"},
        }
        result = filter_llm_call_inputs(inputs)

        assert result["prompt_name"] == "question_generation"
        assert result["prompt_version"] == 3
        assert result["temperature"] == 0.7
        assert result["max_tokens"] == 500
        assert result["has_json_schema"] is True

        # Message content not in result
        assert "messages" not in result
        assert "SECRET RESUME CONTENT" not in str(result)
        assert "provider" not in result

    def test_provider_filter_llm_inputs(self):
        """app.ai.provider._filter_llm_inputs removes message bodies and provider."""
        from app.ai.provider import _filter_llm_inputs

        inputs = {
            "provider": "sensitive_provider",
            "prompt_name": "turn_analysis",
            "prompt_version": 2,
            "messages": [{"role": "user", "content": "HIDDEN ROOT CAUSE: DB FAIL"}],
            "temperature": 0.0,
            "max_tokens": 256,
            "json_schema": None,
        }
        result = _filter_llm_inputs(inputs)

        assert result["prompt_name"] == "turn_analysis"
        assert result["prompt_version"] == 2
        assert result["temperature"] == 0.0
        assert result["max_tokens"] == 256
        assert result["has_json_schema"] is False
        assert "messages" not in result
        assert "provider" not in result
        assert "HIDDEN ROOT CAUSE" not in str(result)


# ---------------------------------------------------------------------------
# Test 4: Evaluation input filter
# ---------------------------------------------------------------------------

class TestEvaluationFilter:
    """filter_evaluation_inputs and _filter_evaluation_inputs redact DB session and provider."""

    def test_filters_db_and_provider(self):
        """filter_evaluation_inputs removes DB session and provider objects."""
        from app.graph.observability import filter_evaluation_inputs

        inputs = {
            "session_id": "session-123",
            "user_id": "user-456",
            "db": "fake_db_session",
            "provider": "fake_provider",
            "seed": 42,
        }
        result = filter_evaluation_inputs(inputs)

        assert result["session_id"] == "session-123"
        assert result["seed"] == 42
        assert "db" not in result
        assert "provider" not in result
        assert "user_id" not in result  # not needed in eval trace

    def test_service_filter_evaluation_inputs(self):
        """app.services.evaluation_service._filter_evaluation_inputs removes DB and provider."""
        from app.services.evaluation_service import _filter_evaluation_inputs

        inputs = {
            "session_id": "session-789",
            "user_id": "user-000",
            "db": "fake_db_session",
            "provider": "fake_provider",
            "seed": None,
        }
        result = _filter_evaluation_inputs(inputs)

        assert result["session_id"] == "session-789"
        assert result["seed"] is None
        assert "db" not in result
        assert "provider" not in result
        assert "user_id" not in result


# ---------------------------------------------------------------------------
# Test 5: build_invoke_metadata
# ---------------------------------------------------------------------------

class TestInvokeMetadata:
    """build_invoke_metadata produces safe, structured metadata."""

    def test_metadata_contains_expected_keys(self):
        """Metadata includes session_id, mode, role, depth, model_profile, flag."""
        from app.graph.observability import build_invoke_metadata

        result = build_invoke_metadata(
            session_id="sess-123",
            user_id="user-456",
            mode="product_sense",
            role="pm",
            depth="short",
            model_profile="openai-fast",
            langgraph_enabled=True,
        )

        assert result["session_id"] == "sess-123"
        assert result["user_id"] == "user-456"
        assert result["mode"] == "product_sense"
        assert result["role"] == "pm"
        assert result["depth"] == "short"
        assert result["model_profile"] == "openai-fast"
        assert result["langgraph_enabled"] is True

    def test_no_secrets_in_metadata(self):
        """Metadata contains no API keys or secrets."""
        from app.graph.observability import build_invoke_metadata

        result = build_invoke_metadata(
            session_id="test",
            user_id="test",
            mode="test",
            role="test",
            depth="test",
            model_profile="test",
        )

        serialized = str(result)
        assert "sk-" not in serialized
        assert "lsv2_" not in serialized
        assert "CHANGE-ME" not in serialized
        assert "secret" not in serialized.lower()


# ---------------------------------------------------------------------------
# Test 6: No secrets appear in traced payloads
# ---------------------------------------------------------------------------

class TestNoSecretsInTracedPayloads:
    """Ensure no API keys or secrets leak into any LangSmith payload."""

    def test_no_api_keys_in_llm_filter_output(self):
        """filter_llm_call_inputs never includes API key values."""
        os.environ["OPENAI_API_KEY"] = "sk-test-secret-key-12345"
        try:
            from app.graph.observability import filter_llm_call_inputs

            result = filter_llm_call_inputs(
                {
                    "provider": None,
                    "prompt_name": "test",
                    "prompt_version": 1,
                    "messages": [],
                }
            )
            serialized = str(result)
            assert "sk-test-secret" not in serialized
        finally:
            os.environ.pop("OPENAI_API_KEY", None)

    def test_no_api_keys_in_metadata(self):
        """build_invoke_metadata never includes API key values."""
        os.environ["AIC_SESSION_SECRET_KEY"] = "super-secret-session-key"
        try:
            from app.graph.observability import build_invoke_metadata

            result = build_invoke_metadata(
                session_id="test",
                user_id="test",
                mode="test",
                role="test",
                depth="test",
                model_profile="test",
            )
            serialized = str(result)
            assert "super-secret" not in serialized
        finally:
            os.environ.pop("AIC_SESSION_SECRET_KEY", None)


# ---------------------------------------------------------------------------
# Test 7: No hidden state leakage via graph nodes
# ---------------------------------------------------------------------------

class TestHiddenStateLeakage:
    """Verify graph state does not contain forbidden hidden-state keys."""

    def test_graph_state_has_no_hidden_root_cause(self):
        """TurnGraphState type hints do not include hidden_root_cause."""
        from app.graph.state import TurnGraphState

        # hidden_root_cause should never be in the state TypedDict
        annotations = TurnGraphState.__annotations__
        assert "hidden_root_cause" not in annotations
        assert "scenario_state" not in annotations
        assert "pushback_state" not in annotations
        assert "follow_up_queue" not in annotations
        assert "guardrail_counters" not in annotations

    def test_graph_state_has_no_api_keys(self):
        """TurnGraphState type hints do not include API key fields."""
        from app.graph.state import TurnGraphState

        annotations = TurnGraphState.__annotations__
        for key in annotations:
            assert "api_key" not in key.lower()
            assert "secret" not in key.lower()
            assert "token" not in key.lower()


# ---------------------------------------------------------------------------
# Test 8: Traceable callback execution with single inputs dict
# ---------------------------------------------------------------------------

class TestTraceableCallbackExecution:
    """Verify callbacks run cleanly under LangSmith @traceable execution."""

    async def test_metadata_only_node_traceable_callback(self):
        """metadata_only_node process_inputs/process_outputs run without exception."""
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = "dummy-key"
        try:
            from app.graph.observability import metadata_only_node

            @metadata_only_node("test_analyzing_node")
            async def dummy_node(state):
                return {
                    "hidden_root_cause": "sensitive scenario state",
                    "turn_index": state.get("turn_index", 0) + 1,
                    "session_id": state.get("session_id"),
                }

            input_state = {
                "session_id": "test-session-123",
                "user_id": "user-456",
                "turn_index": 2,
                "hidden_root_cause": "DO NOT LOG THIS CAUSE",
                "answer_text": "Sensitive candidate text",
            }

            result = await dummy_node(input_state)
            assert result["turn_index"] == 3
            assert result["session_id"] == "test-session-123"
        finally:
            os.environ.pop("LANGSMITH_TRACING", None)
            os.environ.pop("LANGSMITH_API_KEY", None)

    async def test_termination_only_node_traceable_callback(self):
        """termination_only_node process_inputs/process_outputs run without exception."""
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = "dummy-key"
        try:
            from app.graph.observability import termination_only_node

            @termination_only_node("test_termination_node")
            async def dummy_term_node(state):
                return {
                    "is_finished": True,
                    "termination_reason": "cost_cap",
                    "termination_warning": "Warning budget",
                    "hidden_budget_state": {"internal_secrets": True},
                }

            input_state = {
                "session_id": "test-session-term",
                "user_id": "user-789",
                "turn_index": 5,
            }

            result = await dummy_term_node(input_state)
            assert result["is_finished"] is True
            assert result["termination_reason"] == "cost_cap"
        finally:
            os.environ.pop("LANGSMITH_TRACING", None)
            os.environ.pop("LANGSMITH_API_KEY", None)

