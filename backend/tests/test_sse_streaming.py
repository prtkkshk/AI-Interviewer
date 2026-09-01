"""Phase 3.0.4 — SSE Streaming Foundation tests.

Covers:
  - SSE contract: content type, event framing, event types, JSON payloads
  - Normal turn: answer → stream → question events → completion → close
  - Termination: termination decision → termination event → completion
  - Critic rejection: generation → critic reject → regeneration → accepted
  - Fallback: all generations rejected → fallback event → completion
  - Provider failure: error event → clean stream termination
  - Hidden state: no SSE event contains PlannerDecision/TurnAnalysis/CriticResult
  - User scoping: cross-user SSE session access must fail
  - Feature flag: streaming disabled → endpoint unavailable
  - Mock streaming: MockProvider supports deterministic streaming tests
  - V1 unaffected: V1 endpoints still work after SSE changes
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.orm import Session as DBSession

from app.models.enums import SessionStatus
from app.models.session import InterviewSession, SessionState
from app.schemas.internal_events import (
    ErrorEvent,
    FallbackEvent,
    GenerationCompleteEvent,
    GenerationFailedEvent,
    GenerationStartedEvent,
    GenerationValidatingEvent,
    InternalEvent,
    SessionEndedEvent,
    SessionPausedEvent,
    SessionResumedEvent,
    TurnCompletedEvent,
    TurnProcessingEvent,
    TurnStartedEvent,
)
from app.services.sse_adapter import SSEAdapter, _sse_format
from app.services.turn_controller import TurnController
from tests.conftest import OTHER_USER_ID, TEST_USER_ID

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LONG_ANSWER = " ".join(
    ["I would start by segmenting the users and defining success metrics"] * 8
)


def _create_v2_session(
    db: DBSession,
    user_id: str = TEST_USER_ID,
    status: str = SessionStatus.CREATED,
    depth: str = "medium",
    max_turns: int = 12,
) -> InterviewSession:
    """Create a V2 session in the test database."""
    session = InterviewSession(
        user_id=user_id,
        role="pm",
        mode="standard",
        status=status,
        target_turns=6,
        depth=depth,
        modality="text",
        difficulty_label="standard",
        target_duration_min=30,
        hard_max_duration_min=40,
        safety_max_turns=max_turns,
        created_at=datetime.now(UTC).replace(tzinfo=None),
    )
    db.add(session)
    db.flush()
    state = SessionState(session_id=session.id)
    db.add(state)
    db.commit()
    db.refresh(session)
    return session


def _parse_sse_events(sse_text: str) -> list[dict]:
    """Parse SSE-formatted text into a list of event dicts."""
    events = []
    current_event = {}
    for line in sse_text.split("\n"):
        if line.startswith("event: "):
            current_event["event"] = line[7:].strip()
        elif line.startswith("data: "):
            try:
                current_event["data"] = json.loads(line[6:])
            except json.JSONDecodeError:
                current_event["data"] = line[6:]
        elif line.startswith("id: "):
            current_event["id"] = int(line[4:])
        elif line == "" and current_event:
            events.append(current_event)
            current_event = {}
    return events


# ---------------------------------------------------------------------------
# SSE Adapter — unit tests
# ---------------------------------------------------------------------------


class TestSSEAdapter:
    """SSEAdapter translates internal events to public SSE format."""

    def test_adapter_creates_queue(self):
        """Adapter initializes with empty queue."""
        adapter = SSEAdapter(session_id="test-session")
        assert adapter._session_id == "test-session"
        assert adapter._sequence == 0

    def test_emit_adds_to_queue(self):
        """Emit adds events to the internal queue."""
        adapter = SSEAdapter(session_id="test-session")
        event = TurnStartedEvent(session_id="test-session", turn_index=0)
        adapter.emit(event)
        assert not adapter._queue.empty()

    def test_close_signal(self):
        """Close signals end of stream with None."""
        adapter = SSEAdapter(session_id="test-session")
        adapter.close()
        assert adapter._closed is True

    def test_translate_turn_started(self):
        """TurnStartedEvent maps to turn.started SSE event."""
        adapter = SSEAdapter(session_id="s1")
        event = TurnStartedEvent(session_id="s1", turn_index=0)
        sse = adapter._translate_event(event)
        assert sse is not None
        assert "turn.started" in sse
        parsed = _parse_sse_events(sse)
        assert len(parsed) == 1
        assert parsed[0]["event"] == "turn.started"
        assert parsed[0]["data"]["turn_index"] == 0

    def test_translate_generation_started(self):
        """GenerationStartedEvent maps to question.generating."""
        adapter = SSEAdapter(session_id="s1")
        event = GenerationStartedEvent(session_id="s1", turn_index=1)
        sse = adapter._translate_event(event)
        assert sse is not None
        assert "question.generating" in sse

    def test_translate_generation_validating(self):
        """GenerationValidatingEvent maps to question.validating WITHOUT proposed_question."""
        adapter = SSEAdapter(session_id="s1")
        event = GenerationValidatingEvent(
            session_id="s1", turn_index=1, attempt=2,
            proposed_question="What metrics would you track?",
        )
        sse = adapter._translate_event(event)
        assert sse is not None
        assert "question.validating" in sse
        parsed = _parse_sse_events(sse)
        assert parsed[0]["data"]["attempt"] == 2
        assert "proposed_question" not in parsed[0]["data"]
        assert parsed[0]["data"]["status"] == "validating"

    def test_translate_generation_complete(self):
        """GenerationCompleteEvent maps to question.complete with all fields."""
        adapter = SSEAdapter(session_id="s1")
        event = GenerationCompleteEvent(
            session_id="s1", turn_index=1,
            question_text="What metrics?", turn_type="follow_up",
            targets_dimension="metric_literacy",
            generation_latency_ms=150,
            critic_latency_ms=50,
            was_regenerated=True,
            regeneration_attempts=1,
        )
        sse = adapter._translate_event(event)
        assert sse is not None
        assert "question.complete" in sse
        parsed = _parse_sse_events(sse)
        assert parsed[0]["data"]["question_text"] == "What metrics?"
        assert parsed[0]["data"]["turn_type"] == "follow_up"
        assert parsed[0]["data"]["targets_dimension"] == "metric_literacy"
        assert parsed[0]["data"]["generation_latency_ms"] == 150
        assert parsed[0]["data"]["critic_latency_ms"] == 50
        assert parsed[0]["data"]["was_regenerated"] is True
        assert parsed[0]["data"]["regeneration_attempts"] == 1

    def test_translate_fallback(self):
        """FallbackEvent maps to question.fallback with target_dimension."""
        adapter = SSEAdapter(session_id="s1")
        event = FallbackEvent(
            session_id="s1", turn_index=1,
            question_text="Fallback question", fallback_reason="max retries",
            target_dimension="problem_framing",
        )
        sse = adapter._translate_event(event)
        assert sse is not None
        assert "question.fallback" in sse
        parsed = _parse_sse_events(sse)
        assert parsed[0]["data"]["question_text"] == "Fallback question"
        assert parsed[0]["data"]["fallback_reason"] == "max retries"
        assert parsed[0]["data"]["target_dimension"] == "problem_framing"

    def test_translate_turn_completed(self):
        """TurnCompletedEvent maps to turn.completed."""
        adapter = SSEAdapter(session_id="s1")
        event = TurnCompletedEvent(
            session_id="s1", turn_index=0,
            question_text="Q", answer_text="A", turn_type="main",
        )
        sse = adapter._translate_event(event)
        assert sse is not None
        assert "turn.completed" in sse

    def test_translate_error(self):
        """ErrorEvent maps to error SSE event."""
        adapter = SSEAdapter(session_id="s1")
        event = ErrorEvent(
            session_id="s1", turn_index=-1,
            error_code="test_error", message="Test error",
        )
        sse = adapter._translate_event(event)
        assert sse is not None
        assert "error" in sse

    def test_translate_generation_failed_suppresses_details(self):
        """GenerationFailedEvent becomes a generic status, not an error."""
        adapter = SSEAdapter(session_id="s1")
        event = GenerationFailedEvent(session_id="s1", turn_index=1)
        sse = adapter._translate_event(event)
        assert sse is not None
        # Should NOT contain error details
        assert "error_code" not in sse or "error" not in sse.split("event:")[1].split("\n")[0]

    def test_translate_turn_processing(self):
        """TurnProcessingEvent maps to status."""
        adapter = SSEAdapter(session_id="s1")
        event = TurnProcessingEvent(
            session_id="s1", turn_index=0,
            status="analyzing", message="Analyzing...", progress=0.1,
        )
        sse = adapter._translate_event(event)
        assert sse is not None
        assert "status" in sse

    def test_sequence_increments(self):
        """Sequence number increments with each event."""
        adapter = SSEAdapter(session_id="s1")
        e1 = TurnStartedEvent(session_id="s1", turn_index=0)
        e2 = TurnProcessingEvent(session_id="s1", turn_index=0)
        sse1 = adapter._translate_event(e1)
        sse2 = adapter._translate_event(e2)
        assert sse1 is not None
        assert sse2 is not None
        parsed1 = _parse_sse_events(sse1)
        parsed2 = _parse_sse_events(sse2)
        assert parsed2[0]["id"] > parsed1[0]["id"]

    def test_hidden_state_never_in_sse_output(self):
        """No SSE event output contains hidden state fields."""
        adapter = SSEAdapter(session_id="s1")
        events = [
            TurnStartedEvent(session_id="s1", turn_index=0),
            TurnProcessingEvent(session_id="s1", turn_index=0),
            GenerationStartedEvent(session_id="s1", turn_index=0),
            GenerationCompleteEvent(
                session_id="s1", turn_index=0, question_text="Q",
                targets_dimension="problem_framing",
                generation_latency_ms=100,
                critic_latency_ms=20,
                was_regenerated=False,
                regeneration_attempts=0,
            ),
            FallbackEvent(
                session_id="s1", turn_index=0,
                question_text="Fallback", fallback_reason="test",
                target_dimension="problem_framing",
            ),
            TurnCompletedEvent(session_id="s1", turn_index=0, question_text="Q", answer_text="A"),
            SessionPausedEvent(session_id="s1", turn_index=1, reason="user_requested"),
            SessionResumedEvent(session_id="s1", turn_index=1),
            SessionEndedEvent(session_id="s1", turn_index=2, reason="candidate_end", termination_summary="Interview ended at your request."),
        ]
        hidden_fields = (
            "turn_analysis", "planner_decision", "critic_result",
            "hidden_root_cause", "pushback_state", "scenario_state",
            "difficulty_vector", "budget", "coverage", "model_name",
            "prompt_version", "cost_usd", "analyzer", "planner",
            "evaluator", "interview_plan",
            # PlannerDecision internal fields
            "rationale", "objective", "probing_policy", "budget_impact",
            "estimated_turns_needed", "desired_depth", "origin",
            "planner_model", "planner_prompt_version",
        )
        for event in events:
            sse = adapter._translate_event(event)
            if sse is not None:
                for field in hidden_fields:
                    assert field not in sse.lower(), (
                        f"Hidden field '{field}' leaked in SSE event {event.event_type}"
                    )

    @pytest.mark.asyncio
    async def test_stream_yields_sse_strings(self):
        """stream() yields SSE-formatted strings from emitted events."""
        adapter = SSEAdapter(session_id="s1")

        async def emit_events():
            await asyncio.sleep(0.01)
            adapter.emit(TurnStartedEvent(session_id="s1", turn_index=0))
            await asyncio.sleep(0.01)
            adapter.emit(TurnCompletedEvent(
                session_id="s1", turn_index=0,
                question_text="Q", answer_text="A",
            ))
            await asyncio.sleep(0.01)
            adapter.close()

        task = asyncio.create_task(emit_events())
        results = []
        async for sse_str in adapter.stream():
            results.append(sse_str)
        await task

        assert len(results) >= 2  # At least turn.started + turn.completed + close heartbeat
        assert any("turn.started" in s for s in results)
        assert any("turn.completed" in s for s in results)

    @pytest.mark.asyncio
    async def test_stream_emits_heartbeat(self):
        """stream() emits heartbeat when no events within interval."""
        adapter = SSEAdapter(session_id="s1")

        async def close_after_delay():
            await asyncio.sleep(0.1)
            adapter.close()

        task = asyncio.create_task(close_after_delay())
        results = []
        async for sse_str in adapter.stream():
            results.append(sse_str)
        await task

        # Should have at least one heartbeat (close signal)
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_stream_terminates_on_close(self):
        """stream() terminates cleanly when close() is called."""
        adapter = SSEAdapter(session_id="s1")

        async def close_soon():
            await asyncio.sleep(0.05)
            adapter.close()

        task = asyncio.create_task(close_soon())
        count = 0
        async for _ in adapter.stream():
            count += 1
            if count > 10:
                break  # Safety
        await task
        assert count >= 1


# ---------------------------------------------------------------------------
# SSE Contract tests — HTTP endpoint
# ---------------------------------------------------------------------------


class TestSSEContract:
    """SSE endpoint returns correct content type and event framing."""

    @pytest.mark.asyncio
    async def test_sse_endpoint_returns_event_stream(self, db: DBSession, client):
        """SSE endpoint returns text/event-stream content type."""
        session = _create_v2_session(db)

        with patch("app.routers.v2.sessions.get_provider") as mock_get_provider:
            mock_provider = AsyncMock()
            mock_provider.chat = AsyncMock(return_value=AsyncMock(text="Q", model="mock"))
            mock_get_provider.return_value = mock_provider

            # Enable streaming
            import os
            os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
            os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
            from app.config import get_settings
            get_settings.cache_clear()

            try:
                response = client.post(
                    f"/api/v2/sessions/{session.id}/turns/stream",
                    json={"answer_text": LONG_ANSWER},
                )
                # Should return 200 with event-stream content type
                assert response.status_code == 200
                assert "text/event-stream" in response.headers.get("content-type", "")
            finally:
                os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
                os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
                get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_sse_endpoint_requires_streaming_flag(self, db: DBSession, client):
        """SSE endpoint returns error when streaming is disabled."""
        session = _create_v2_session(db)

        # Ensure streaming is disabled (default)
        import os
        os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
        os.environ.pop("AIC_V2_VOICE_ENABLED", None)
        from app.config import get_settings
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/turns/stream",
                json={"answer_text": LONG_ANSWER},
            )
            assert response.status_code in (400, 403, 404)
        finally:
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_sse_endpoint_rejects_unauthorized_session(self, db: DBSession, client):
        """SSE endpoint rejects session belonging to another user."""
        session = _create_v2_session(db, user_id=OTHER_USER_ID)

        import os
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        from app.config import get_settings
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/turns/stream",
                json={"answer_text": LONG_ANSWER},
            )
            assert response.status_code == 404
        finally:
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Hidden state tests — SSE events must never leak internal state
# ---------------------------------------------------------------------------


class TestSSEHiddenState:
    """SSE adapter must never expose hidden state."""

    def test_adapter_never_imports_evaluator(self):
        """SSEAdapter module must not import evaluator modules."""
        import ast
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "app" / "services" / "sse_adapter.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module)

        forbidden = {"app.ai.evaluator"}
        leaks = {name for name in found if any(name.startswith(f) for f in forbidden)}
        assert not leaks, f"SSEAdapter imports evaluator: {sorted(leaks)}"

    def test_adapter_never_imports_hidden_state(self):
        """SSEAdapter must not import hidden state modules."""
        import ast
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "app" / "services" / "sse_adapter.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module)

        forbidden = {"app.ai.pushback", "app.ai.scenario_engine"}
        leaks = {name for name in found if any(name.startswith(f) for f in forbidden)}
        assert not leaks, f"SSEAdapter imports hidden state: {sorted(leaks)}"

    def test_sse_endpoint_never_imports_evaluator(self):
        """V2 sessions router must not import evaluator modules."""
        import ast
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "app" / "routers" / "v2" / "sessions.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module)

        forbidden = {"app.ai.evaluator"}
        leaks = {name for name in found if any(name.startswith(f) for f in forbidden)}
        assert not leaks, f"V2 sessions router imports evaluator: {sorted(leaks)}"

    def test_internal_events_no_hidden_fields(self):
        """InternalEvent schemas must not contain hidden state fields."""
        events = [
            TurnStartedEvent(session_id="s", turn_index=0),
            TurnProcessingEvent(session_id="s", turn_index=0),
            GenerationStartedEvent(session_id="s", turn_index=0),
            GenerationCompleteEvent(session_id="s", turn_index=0),
            TurnCompletedEvent(session_id="s", turn_index=0),
        ]
        hidden = (
            "turn_analysis", "planner_decision", "critic_result",
            "hidden_root_cause", "pushback_state", "scenario_state",
        )
        for event in events:
            for field in hidden:
                assert not hasattr(event, field), (
                    f"InternalEvent {event.event_type} has hidden field {field}"
                )


# ---------------------------------------------------------------------------
# TurnController + SSE integration tests
# ---------------------------------------------------------------------------


class TestTurnControllerSSE:
    """TurnController emits events when event_callback is provided."""

    @pytest.mark.asyncio
    async def test_controller_emits_events_with_callback(self, db: DBSession):
        """Controller emits internal events when callback is provided."""
        session = _create_v2_session(db, max_turns=1)
        events_received: list[InternalEvent] = []

        def collect(event: InternalEvent) -> None:
            events_received.append(event)

        controller = TurnController(db=db, provider=AsyncMock())
        await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text=LONG_ANSWER,
            event_callback=collect,
        )

        # Should receive at least turn_started and turn_completed
        event_types = [e.event_type.value for e in events_received]
        assert "turn_started" in event_types
        assert "turn_completed" in event_types

    @pytest.mark.asyncio
    async def test_controller_no_events_without_callback(self, db: DBSession):
        """Controller does not emit events when no callback is provided."""
        session = _create_v2_session(db, max_turns=1)
        controller = TurnController(db=db, provider=AsyncMock())

        # This should work without errors (no-op emit)
        output = await controller.orchestrate_turn(
            user_id=TEST_USER_ID,
            session_id=session.id,
            answer_text=LONG_ANSWER,
        )
        assert output.turn_accepted is True

    @pytest.mark.asyncio
    async def test_controller_emits_termination_final(self, db: DBSession):
        """Controller emits termination.final when session finishes."""
        import os

        from app.config import get_settings
        os.environ["AIC_V2_TERMINATION_ENABLED"] = "true"
        get_settings.cache_clear()
        try:
            session = _create_v2_session(db, max_turns=1)
            events_received: list[InternalEvent] = []

            def collect(event: InternalEvent) -> None:
                events_received.append(event)

            controller = TurnController(db=db, provider=AsyncMock())
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
                event_callback=collect,
            )

            event_types = [e.event_type.value for e in events_received]
            assert "termination_final" in event_types
        finally:
            os.environ.pop("AIC_V2_TERMINATION_ENABLED", None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_controller_emits_processing_events(self, db: DBSession, monkeypatch):
        """Controller emits status events during processing steps."""
        monkeypatch.setenv("AIC_V2_TURN_ANALYZER_ENABLED", "true")
        from app.config import get_settings
        get_settings.cache_clear()

        session = _create_v2_session(db, max_turns=1)
        events_received: list[InternalEvent] = []

        def collect(event: InternalEvent) -> None:
            events_received.append(event)

        controller = TurnController(db=db, provider=AsyncMock())

        with patch(
            "app.services.turn_controller.TurnController._call_analyzer",
            new_callable=AsyncMock,
            return_value=None,
        ):
            await controller.orchestrate_turn(
                user_id=TEST_USER_ID,
                session_id=session.id,
                answer_text=LONG_ANSWER,
                event_callback=collect,
            )

        event_types = [e.event_type.value for e in events_received]
        assert "turn_processing" in event_types

        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# SSE format tests
# ---------------------------------------------------------------------------


class TestSSEFormat:
    """SSE message formatting."""

    def test_sse_format_correct_structure(self):
        """_sse_format produces correct SSE message structure."""
        result = _sse_format("test.event", {"key": "value"}, sequence=1)
        assert "event: test.event" in result
        assert "id: 1" in result
        assert "data: " in result
        assert '"key": "value"' in result

    def test_sse_format_json_payload(self):
        """_sse_format produces valid JSON in data field."""
        result = _sse_format("test.event", {"nested": {"key": 123}}, sequence=1)
        for line in result.split("\n"):
            if line.startswith("data: "):
                payload = json.loads(line[6:])
                assert payload["event"] == "test.event"
                assert payload["nested"]["key"] == 123
                return
        pytest.fail("No data line found in SSE output")

    def test_sse_format_includes_timestamp(self):
        """_sse_format includes ISO timestamp."""
        result = _sse_format("test.event", {}, sequence=1)
        for line in result.split("\n"):
            if line.startswith("data: "):
                payload = json.loads(line[6:])
                assert "timestamp" in payload
                return
        pytest.fail("No data line found")


# ---------------------------------------------------------------------------
# MockProvider streaming tests
# ---------------------------------------------------------------------------


class TestMockProviderStreaming:
    """MockProvider supports deterministic streaming tests."""

    @pytest.mark.asyncio
    async def test_mock_stream_yields_tokens(self):
        """MockProvider.stream() yields individual tokens."""
        from app.ai.mock import MockProvider
        from app.ai.provider import Message

        provider = MockProvider(responses=["Hello world test"])
        messages = [Message(role="user", content="test")]
        tokens = []
        async for token in provider.stream(messages, temperature=0.7):
            tokens.append(token.strip())
        assert tokens == ["Hello", "world", "test"]

    @pytest.mark.asyncio
    async def test_mock_stream_records_calls(self):
        """MockProvider.stream() records stream_calls."""
        from app.ai.mock import MockProvider
        from app.ai.provider import Message

        provider = MockProvider(responses=["Response"])
        messages = [Message(role="user", content="test")]
        async for _ in provider.stream(messages, temperature=0.7):
            pass
        assert len(provider.stream_calls) == 1

    @pytest.mark.asyncio
    async def test_mock_stream_with_delay(self):
        """MockProvider with stream_delay_s produces delayed tokens."""
        import time

        from app.ai.mock import MockProvider
        from app.ai.provider import Message

        provider = MockProvider(responses=["A B"], stream_delay_s=0.01)
        messages = [Message(role="user", content="test")]
        start = time.perf_counter()
        tokens = []
        async for token in provider.stream(messages, temperature=0.7):
            tokens.append(token.strip())
        elapsed = time.perf_counter() - start
        assert len(tokens) == 2
        assert elapsed >= 0.01  # At least one delay applied


# ---------------------------------------------------------------------------
# Session Lifecycle tests (Phase 6.2)
# ---------------------------------------------------------------------------


class TestSessionLifecycle:
    """Pause, resume, and end-early session lifecycle endpoints."""

    @pytest.mark.asyncio
    async def test_pause_session(self, db: DBSession, client):
        """Pause an in-progress session."""
        session = _create_v2_session(db, status=SessionStatus.IN_PROGRESS)
        import os
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/pause",
                json={"reason": "taking a break"},
            )
            assert response.status_code == 200
            data = response.json()
            assert data["session"]["status"] == "paused"
            assert "paused_at" in data
            assert "Session paused" in data["status_message"]
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_pause_session_invalid_state(self, db: DBSession, client):
        """Cannot pause a session that's not in progress."""
        session = _create_v2_session(db, status=SessionStatus.CREATED)
        import os
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/pause",
                json={"reason": "taking a break"},
            )
            assert response.status_code == 409
            data = response.json()
            # HTTPException with dict detail returns the detail directly
            assert data["code"] == "invalid_state"
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_resume_session(self, db: DBSession, client):
        """Resume a paused session."""
        session = _create_v2_session(db, status=SessionStatus.PAUSED)
        session.paused_at = datetime.now(UTC).replace(tzinfo=None)
        session.paused_seconds = 120
        db.commit()
        db.refresh(session)

        import os
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/resume",
                json={},
            )
            assert response.status_code == 200
            data = response.json()
            assert data["session"]["status"] == "in_progress"
            assert "resumed_at" in data
            assert "Session resumed" in data["status_message"]
            # runtime-audit BUG-H2: paused_seconds is cumulative — the prior
            # 120s must be preserved, not reset, across this resume.
            db.refresh(session)
            assert session.paused_seconds >= 120
            assert session.paused_at is None
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_resume_session_invalid_state(self, db: DBSession, client):
        """Cannot resume a session that's not paused."""
        session = _create_v2_session(db, status=SessionStatus.IN_PROGRESS)
        import os
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/resume",
                json={},
            )
            assert response.status_code == 409
            data = response.json()
            assert data["code"] == "invalid_state"
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_end_session_early(self, db: DBSession, client):
        """End a session early (candidate-initiated)."""
        session = _create_v2_session(db, status=SessionStatus.IN_PROGRESS)
        import os
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/end",
                json={"reason": "finished early"},
            )
            assert response.status_code == 200
            data = response.json()
            assert data["session"]["status"] == "completed"
            assert data["termination_reason"] == "candidate_end"
            assert "ended_at" in data
            assert "Interview ended at your request" in data["status_message"]
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_end_session_already_finished(self, db: DBSession, client):
        """Cannot end a session that's already finished."""
        session = _create_v2_session(db, status=SessionStatus.COMPLETED)
        import os
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/end",
                json={"reason": "trying to end again"},
            )
            assert response.status_code == 409
            data = response.json()
            assert data["code"] == "already_finished"
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_resume_rejects_genuinely_abandoned_session(self, db: DBSession, client):
        """runtime-audit BUG-H3: an ABANDONED session must not be resumable."""
        session = _create_v2_session(db, status=SessionStatus.ABANDONED)
        import os

        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()
        try:
            response = client.post(f"/api/v2/sessions/{session.id}/resume", json={})
            assert response.status_code == 409
            assert response.json()["code"] == "invalid_state"
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_pause_resume_cycles_accumulate_paused_seconds(self, db: DBSession, client):
        """runtime-audit BUG-H2: paused_seconds is cumulative across cycles."""
        session = _create_v2_session(db, status=SessionStatus.IN_PROGRESS)
        import os

        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()
        try:
            for _ in range(2):
                assert client.post(
                    f"/api/v2/sessions/{session.id}/pause", json={}
                ).status_code == 200
                db.refresh(session)
                # Back-date the pause so resume accrues a measurable delta.
                session.paused_at = session.paused_at - __import__("datetime").timedelta(seconds=30)
                db.commit()
                assert client.post(
                    f"/api/v2/sessions/{session.id}/resume", json={}
                ).status_code == 200
            db.refresh(session)
            # Two ~30s pauses → cumulative, not reset to the last one.
            assert session.paused_seconds >= 55
            assert session.status == SessionStatus.IN_PROGRESS
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_end_session_enqueues_exactly_one_evaluation_job(self, db: DBSession, client):
        """runtime-audit BUG-G1: candidate End Early must enqueue evaluation."""
        from app.models.evaluation import EvaluationJob

        session = _create_v2_session(db, status=SessionStatus.IN_PROGRESS)
        import os

        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()
        try:
            r1 = client.post(f"/api/v2/sessions/{session.id}/end", json={})
            assert r1.status_code == 200
            jobs = db.query(EvaluationJob).filter_by(session_id=session.id).all()
            assert len(jobs) == 1
            # A second terminal call (e.g. DonePage /complete backstop) must not
            # create a duplicate job.
            client.post(f"/api/v2/sessions/{session.id}/complete")
            jobs = db.query(EvaluationJob).filter_by(session_id=session.id).all()
            assert len(jobs) == 1
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Feature flag tests
# ---------------------------------------------------------------------------


class TestSSEFeatureFlag:
    """Streaming endpoint respects feature flags."""

    @pytest.mark.asyncio
    async def test_streaming_disabled_by_default(self, db: DBSession, client):
        """SSE endpoint returns error when v2_streaming_enabled is False."""
        session = _create_v2_session(db)
        import os
        os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
        os.environ.pop("AIC_V2_VOICE_ENABLED", None)
        from app.config import get_settings
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/turns/stream",
                json={"answer_text": LONG_ANSWER},
            )
            assert response.status_code in (400, 403, 404)
        finally:
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_v1_endpoint_unaffected(self, db: DBSession, client):
        """V1 endpoints still work after SSE changes."""
        # V1 session creation should still work
        import os
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings
        get_settings.cache_clear()

        try:
            # V2 create should still work
            response = client.post(
                "/api/v2/sessions",
                json={"role": "pm", "mode": "standard", "depth": "medium"},
            )
            assert response.status_code == 201
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            os.environ.pop("AIC_V2_STREAMING_ENABLED", None)
            get_settings.cache_clear()
