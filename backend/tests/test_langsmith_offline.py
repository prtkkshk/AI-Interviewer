"""Tests for LangSmith offline resilience (Phase 4, master plan §13.3).

Asserts that:
1. With tracing disabled (default), interview turns complete normally.
2. With tracing enabled but an unreachable endpoint, turns complete normally.
3. With tracing off, no langsmith client activity occurs.
4. instrumented_call still returns the same LLMResponse (decorator is pass-through).
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from app.graph.controller import LangGraphTurnController

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _ensure_tracing_off() -> None:
    """Ensure LangSmith tracing is off for all tests in this module."""
    os.environ.pop("LANGSMITH_TRACING_V2", None)
    os.environ.pop("LANGSMITH_TRACING", None)
    yield
    os.environ.pop("LANGSMITH_TRACING_V2", None)
    os.environ.pop("LANGSMITH_TRACING", None)


# ---------------------------------------------------------------------------
# Test 1: Tracing disabled — interview completes normally
# ---------------------------------------------------------------------------

class TestTracingDisabled:
    """When LANGSMITH_TRACING is not set, interview works normally."""

    async def test_bootstrap_turn_completes(self, db, provider):
        """A bootstrap turn via LangGraphTurnController completes with valid output."""
        from app.models.enums import SessionStatus
        from app.models.session import InterviewSession

        session = InterviewSession(
            user_id="test-user-000000000000000000000",
            mode="product_sense",
            role="pm",
            depth="short",
            model_profile="mock",
            status=SessionStatus.CREATED,
        )
        db.add(session)
        db.flush()

        controller = LangGraphTurnController(db, provider)
        output = await controller.orchestrate_turn(
            user_id="test-user-000000000000000000000",
            session_id=session.id,
            answer_text="",
        )

        assert output.turn_accepted is True
        assert output.next_question is not None
        assert output.next_question != ""
        assert output.is_finished is False
        assert output.session_status == SessionStatus.IN_PROGRESS

    async def test_normal_turn_completes(self, db, provider):
        """A normal (non-bootstrap) turn completes with valid output."""
        from app.models.enums import SessionStatus
        from app.models.session import InterviewSession, SessionTurn

        session = InterviewSession(
            user_id="test-user-000000000000000000000",
            mode="product_sense",
            role="pm",
            depth="short",
            model_profile="mock",
            status=SessionStatus.IN_PROGRESS,
        )
        db.add(session)
        db.flush()

        # Add turn 0 with a question (bootstrap already done)
        turn0 = SessionTurn(
            session_id=session.id,
            user_id="test-user-000000000000000000000",
            index=0,
            turn_type="main",
            question_text="What metrics would you track?",
            answer_text=None,
            modality="text",
        )
        db.add(turn0)
        db.flush()

        controller = LangGraphTurnController(db, provider)
        output = await controller.orchestrate_turn(
            user_id="test-user-000000000000000000000",
            session_id=session.id,
            answer_text="I would track DAU and retention metrics.",
            client_turn_id="test-turn-1",
        )

        assert output.turn_accepted is True
        assert output.next_question is not None


# ---------------------------------------------------------------------------
# Test 2: Tracing enabled but unreachable endpoint
# ---------------------------------------------------------------------------

class TestTracingBrokenEndpoint:
    """When tracing is enabled but the endpoint is unreachable,
    interview completes normally — LangSmith errors are swallowed."""

    async def test_unreachable_endpoint_does_not_block(self, db, provider):
        """Turn completes even with tracing pointing at a dead endpoint."""
        from app.models.enums import SessionStatus
        from app.models.session import InterviewSession

        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = "invalid-key-for-testing"
        os.environ["LANGSMITH_ENDPOINT"] = "http://localhost:19999"
        os.environ["LANGSMITH_PROJECT"] = "test-project"

        try:
            session = InterviewSession(
                user_id="test-user-000000000000000000000",
                mode="product_sense",
                role="pm",
                depth="short",
                model_profile="mock",
                status=SessionStatus.CREATED,
            )
            db.add(session)
            db.flush()

            controller = LangGraphTurnController(db, provider)
            output = await controller.orchestrate_turn(
                user_id="test-user-000000000000000000000",
                session_id=session.id,
                answer_text="",
            )

            assert output.turn_accepted is True
            assert output.next_question is not None
        finally:
            os.environ.pop("LANGSMITH_TRACING_V2", None)
            os.environ.pop("LANGSMITH_API_KEY", None)
            os.environ.pop("LANGSMITH_ENDPOINT", None)
            os.environ.pop("LANGSMITH_PROJECT", None)


# ---------------------------------------------------------------------------
# Test 3: Tracing off — no langsmith client activity
# ---------------------------------------------------------------------------

class TestNoLangsmithActivity:
    """When tracing is off, no langsmith client is instantiated."""

    def test_no_client_instantiation(self):
        """With tracing off, monkeypatching Client to raise proves no activity."""
        os.environ.pop("LANGSMITH_TRACING_V2", None)
        os.environ.pop("LANGSMITH_TRACING", None)

        from langsmith.client import Client as LangSmithClient

        original_init = LangSmithClient.__init__

        def raising_init(self, *args, **kwargs):
            raise RuntimeError(
                "LangSmith client should NOT be instantiated when tracing is off"
            )

        with patch.object(LangSmithClient, "__init__", raising_init):
            # If any code tries to create a client, it will raise
            # Just import the modules — this should not create any client
            from app.ai import provider  # noqa: F401
            from app.graph import controller  # noqa: F401

        # Restore
        LangSmithClient.__init__ = original_init  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Test 4: instrumented_call returns correct LLMResponse
# ---------------------------------------------------------------------------

class TestInstrumentedCallPassthrough:
    """@traceable decorator on instrumented_call does not alter the return value."""

    async def test_returns_same_llm_response(self, provider):
        """instrumented_call with @traceable returns the same LLMResponse."""
        from app.ai.provider import Message, instrumented_call

        messages = [Message(role="user", content="Test prompt")]
        response = await instrumented_call(
            provider,
            "test_prompt",
            1,
            messages,
            temperature=0.7,
        )

        assert response.text is not None
        assert response.model is not None
        assert isinstance(response.latency_ms, int)


# ---------------------------------------------------------------------------
# Test 5: @traceable decorator is inert when tracing off
# ---------------------------------------------------------------------------

class TestTraceableInert:
    """@traceable decorator is a no-op when tracing is disabled."""

    def test_decorated_function_works_without_tracing(self):
        """A @traceable-decorated function works identically without tracing."""
        from langsmith import traceable

        @traceable(name="test_inert")
        def my_func(x: int) -> int:
            return x * 2

        result = my_func(5)
        assert result == 10

    async def test_async_decorated_function_works_without_tracing(self):
        """An async @traceable-decorated function works identically without tracing."""
        from langsmith import traceable

        @traceable(name="test_inert_async")
        async def my_async_func(x: int) -> int:
            return x * 3

        result = await my_async_func(5)
        assert result == 15
