"""V2 API Contract tests.

Phase 1.3 — Tests for the V2 API boundary.
Covers: feature-flag gating, request validation, response schemas,
user scoping, evaluator isolation, error contracts.
"""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.schemas.v2_api import (
    V2AudioTurnRequest,
    V2AudioTurnResponse,
    V2CreateInterviewRequest,
    V2PTTStartRequest,
    V2PTTStartResponse,
    V2SessionListItem,
    V2SessionListResponse,
    V2SessionResponse,
    V2SSEErrorEvent,
    V2SSEQuestionCompleteEvent,
    V2SSEQuestionFallbackEvent,
    V2SSEQuestionGeneratingEvent,
    V2SSEQuestionTokenEvent,
    V2SSESessionCreatedEvent,
    V2SSEStatusEvent,
    V2SSETerminationFinalEvent,
    V2SSETerminationWarningEvent,
    V2SSETurnCompletedEvent,
    V2SSETurnStartedEvent,
    V2SubmitTurnRequest,
    V2TurnResponse,
)
from tests.conftest import OTHER_USER_ID, TEST_USER_ID

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LONG_ANSWER = " ".join(["I would start by segmenting the users and defining success"] * 8)


# ---------------------------------------------------------------------------
# Feature flag gating
# ---------------------------------------------------------------------------


class TestV2FeatureFlagGating:
    """V2 endpoints must return 403 when V2 engine is disabled."""

    @pytest.fixture(autouse=True)
    def _disable_v2(self, monkeypatch):
        monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "false")
        from app.config import get_settings
        get_settings.cache_clear()
        yield
        get_settings.cache_clear()

    def test_create_interview_v2_disabled_returns_403(self, client):
        resp = client.post("/api/v2/sessions", json={"role": "pm"})
        assert resp.status_code == 403
        body = resp.json()
        assert body["code"] == "v2_not_enabled"

    def test_get_session_v2_disabled_returns_403(self, client):
        resp = client.get("/api/v2/sessions/some-id")
        assert resp.status_code == 403

    def test_list_sessions_v2_disabled_returns_403(self, client):
        resp = client.get("/api/v2/sessions")
        assert resp.status_code == 403

    def test_submit_turn_v2_disabled_returns_403(self, client):
        resp = client.post("/api/v2/sessions/some-id/turns", json={"answer_text": "test"})
        assert resp.status_code == 403

    def test_ptt_start_v2_disabled_returns_403(self, client):
        resp = client.post("/api/v2/sessions/some-id/ptt/start", json={"session_id": "some-id"})
        assert resp.status_code == 403

    def test_audio_turn_v2_disabled_returns_403(self, client):
        resp = client.post(
            "/api/v2/sessions/some-id/audio",
            json={"session_id": "some-id"},
        )
        assert resp.status_code == 403


@pytest.fixture()
def v2_client(db, provider, monkeypatch):
    """TestClient with V2 engine enabled."""
    monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "true")
    # Need a fresh client since settings are cached
    from app.config import get_settings

    get_settings.cache_clear()

    from app.deps import current_user_id, get_db, get_provider
    from app.main import app

    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_provider] = lambda: provider
    app.dependency_overrides[current_user_id] = lambda: TEST_USER_ID

    with TestClient(app) as c:
        yield c

    app.dependency_overrides.clear()
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Interview creation (V2 enabled)
# ---------------------------------------------------------------------------


class TestV2InterviewCreation:
    """V2 interview creation with valid/invalid requests."""

    def test_create_v2_interview_defaults(self, v2_client):
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm"})
        assert resp.status_code == 201
        body = resp.json()
        assert body["role"] == "pm"
        assert body["mode"] == "standard"
        assert body["depth"] == "medium"
        assert body["difficulty_label"] == "standard"
        assert body["modality"] == "text"
        assert body["status"] == "created"
        assert body["id"]
        assert body["target_duration_minutes"] == 30
        assert body["max_turns"] == 12

    def test_create_v2_interview_with_depth_short(self, v2_client):
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm", "depth": "short"})
        assert resp.status_code == 201
        body = resp.json()
        assert body["depth"] == "short"
        assert body["target_duration_minutes"] == 20

    def test_create_v2_interview_with_depth_complete(self, v2_client):
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm", "depth": "complete"})
        assert resp.status_code == 201
        body = resp.json()
        assert body["depth"] == "complete"
        assert body["target_duration_minutes"] == 60

    def test_create_v2_interview_with_modality_voice(self, v2_client):
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm", "modality": "voice"})
        assert resp.status_code == 201
        body = resp.json()
        assert body["modality"] == "voice"

    def test_create_v2_interview_invalid_depth(self, v2_client):
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm", "depth": "invalid"})
        assert resp.status_code == 422

    def test_create_v2_interview_invalid_modality(self, v2_client):
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm", "modality": "telepathy"})
        assert resp.status_code == 422

    def test_create_v2_interview_unknown_field_rejected(self, v2_client):
        """extra=forbid prevents leaking internal state via request."""
        resp = v2_client.post(
            "/api/v2/sessions",
            json={"role": "pm", "hidden_root_cause": "secret"},
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Turn submission (V2 enabled)
# ---------------------------------------------------------------------------


class TestV2TurnSubmission:
    """V2 turn submission contract."""

    @pytest.fixture()
    def v2_client(self, db, provider, monkeypatch):
        """TestClient with V2 engine enabled."""
        monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "true")
        from app.config import get_settings

        get_settings.cache_clear()

        from app.deps import current_user_id, get_db, get_provider
        from app.main import app

        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_provider] = lambda: provider
        app.dependency_overrides[current_user_id] = lambda: TEST_USER_ID

        with TestClient(app) as c:
            yield c
        app.dependency_overrides.clear()
        get_settings.cache_clear()

    def _create_session(self, client) -> str:
        resp = client.post("/api/v2/sessions", json={"role": "pm"})
        assert resp.status_code == 201
        return resp.json()["id"]

    def test_submit_turn_valid(self, v2_client):
        session_id = self._create_session(v2_client)
        resp = v2_client.post(
            f"/api/v2/sessions/{session_id}/turns",
            json={"answer_text": LONG_ANSWER},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["turn_accepted"] is True
        assert body["turn_index"] == 0
        assert body["session"]["total_turns_completed"] == 1
        assert body["is_finished"] is False

    def test_submit_turn_with_client_turn_id(self, v2_client):
        session_id = self._create_session(v2_client)
        resp = v2_client.post(
            f"/api/v2/sessions/{session_id}/turns",
            json={"answer_text": LONG_ANSWER, "client_turn_id": "ct-001"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["client_turn_id"] == "ct-001"

    def test_submit_turn_empty_answer_bootstraps_opening_question(self, v2_client):
        """An empty answer on a fresh session is the opening-question bootstrap
        the frontend sends on load. It must be accepted and return the first
        question, not 422 (TurnController._bootstrap_opening_question)."""
        session_id = self._create_session(v2_client)
        resp = v2_client.post(
            f"/api/v2/sessions/{session_id}/turns",
            json={"answer_text": ""},
        )
        assert resp.status_code == 200
        assert resp.json()["next_question"]

    def test_submit_turn_missing_answer_rejected(self, v2_client):
        session_id = self._create_session(v2_client)
        resp = v2_client.post(
            f"/api/v2/sessions/{session_id}/turns",
            json={},
        )
        assert resp.status_code == 422

    def test_submit_turn_duplicate_client_turn_id(self, v2_client):
        session_id = self._create_session(v2_client)
        v2_client.post(
            f"/api/v2/sessions/{session_id}/turns",
            json={"answer_text": LONG_ANSWER, "client_turn_id": "dup-001"},
        )
        resp = v2_client.post(
            f"/api/v2/sessions/{session_id}/turns",
            json={"answer_text": LONG_ANSWER, "client_turn_id": "dup-001"},
        )
        assert resp.status_code == 409
        body = resp.json()
        assert body["code"] == "turn_already_submitted"

    def test_submit_turn_invalid_session(self, v2_client):
        resp = v2_client.post(
            "/api/v2/sessions/nonexistent/turns",
            json={"answer_text": LONG_ANSWER},
        )
        assert resp.status_code == 404

    def test_submit_turn_hidden_state_not_accepted(self, v2_client):
        """Client must not be able to inject hidden state."""
        session_id = self._create_session(v2_client)
        resp = v2_client.post(
            f"/api/v2/sessions/{session_id}/turns",
            json={
                "answer_text": LONG_ANSWER,
                "coverage": {"some": "data"},
                "difficulty_vector": {"level": 3},
                "planner_decision": {"target": "x"},
            },
        )
        assert resp.status_code == 422

    def test_turn_completes_session_at_max_turns(self, v2_client):
        """Session completes when max turns reached."""
        # Create with short depth (still 12 max turns by default)
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm", "depth": "short"})
        session_id = resp.json()["id"]
        max_turns = resp.json()["max_turns"]

        for i in range(max_turns):
            r = v2_client.post(
                f"/api/v2/sessions/{session_id}/turns",
                json={"answer_text": LONG_ANSWER, "client_turn_id": f"turn-{i}"},
            )
            assert r.status_code == 200

        body = r.json()
        assert body["is_finished"] is True
        assert body["termination_reason"] == "safety_turn_budget"
        assert body["session"]["status"] == "completed"


# ---------------------------------------------------------------------------
# User scoping
# ---------------------------------------------------------------------------


class TestV2UserScoping:
    """Every V2 endpoint must enforce user ownership."""

    @pytest.fixture()
    def v2_client(self, db, provider, monkeypatch):
        monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "true")
        from app.config import get_settings

        get_settings.cache_clear()

        from app.deps import current_user_id, get_db, get_provider
        from app.main import app

        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_provider] = lambda: provider
        app.dependency_overrides[current_user_id] = lambda: TEST_USER_ID

        with TestClient(app) as c:
            yield c
        app.dependency_overrides.clear()
        get_settings.cache_clear()

    def _create_session(self, client) -> str:
        resp = client.post("/api/v2/sessions", json={"role": "pm"})
        return resp.json()["id"]

    def test_other_user_cannot_get_session(self, v2_client, db, provider, monkeypatch):
        session_id = self._create_session(v2_client)

        # Switch to other user
        monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "true")
        from app.config import get_settings

        get_settings.cache_clear()

        from app.deps import current_user_id, get_db, get_provider
        from app.main import app

        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_provider] = lambda: provider
        app.dependency_overrides[current_user_id] = lambda: OTHER_USER_ID

        with TestClient(app) as other_client:
            resp = other_client.get(f"/api/v2/sessions/{session_id}")
            assert resp.status_code == 404
        app.dependency_overrides.clear()
        get_settings.cache_clear()

    def test_other_user_cannot_submit_turn(self, v2_client, db, provider, monkeypatch):
        session_id = self._create_session(v2_client)

        monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "true")
        from app.config import get_settings

        get_settings.cache_clear()

        from app.deps import current_user_id, get_db, get_provider
        from app.main import app

        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_provider] = lambda: provider
        app.dependency_overrides[current_user_id] = lambda: OTHER_USER_ID

        with TestClient(app) as other_client:
            resp = other_client.post(
                f"/api/v2/sessions/{session_id}/turns",
                json={"answer_text": "hacked"},
            )
            assert resp.status_code == 404
        app.dependency_overrides.clear()
        get_settings.cache_clear()

    def test_unauthenticated_request_rejected(self, db, provider, monkeypatch):
        monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "true")
        from app.config import get_settings

        get_settings.cache_clear()

        from app.deps import get_db, get_provider
        from app.main import app

        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_provider] = lambda: provider
        # Do NOT override current_user_id — let it use the real auth

        with TestClient(app) as c:
            resp = c.post("/api/v2/sessions", json={"role": "pm"})
            assert resp.status_code == 401
        app.dependency_overrides.clear()
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Response isolation — no hidden state leaks
# ---------------------------------------------------------------------------


class TestV2ResponseIsolation:
    """Verify V2 API responses do NOT contain hidden state."""

    @pytest.fixture()
    def v2_client(self, db, provider, monkeypatch):
        monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "true")
        from app.config import get_settings

        get_settings.cache_clear()

        from app.deps import current_user_id, get_db, get_provider
        from app.main import app

        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_provider] = lambda: provider
        app.dependency_overrides[current_user_id] = lambda: TEST_USER_ID

        with TestClient(app) as c:
            yield c
        app.dependency_overrides.clear()
        get_settings.cache_clear()

    def test_session_response_no_hidden_state(self, v2_client):
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm"})
        body = resp.json()
        serialized = str(body)

        hidden_fields = [
            "pushback_state",
            "scenario_state",
            "hidden_root_cause",
            "follow_up_queue",
            "guardrail_counters",
            "difficulty_vector",
            "blueprint",
            "budget",
            "planner_decision",
            "turn_analysis",
            "critic",
            "prompts",
            "cost_usd",
            "provider",
            "model_name",
        ]
        for field in hidden_fields:
            assert field not in serialized, f"Hidden field '{field}' leaked in session response"

    def test_turn_response_no_hidden_state(self, v2_client):
        # Create and submit
        create_resp = v2_client.post("/api/v2/sessions", json={"role": "pm"})
        session_id = create_resp.json()["id"]
        resp = v2_client.post(
            f"/api/v2/sessions/{session_id}/turns",
            json={"answer_text": LONG_ANSWER},
        )
        body = resp.json()
        serialized = str(body)

        hidden_fields = [
            "pushback_state",
            "scenario_state",
            "hidden_root_cause",
            "difficulty_vector",
            "planner_decision",
            "turn_analysis",
            "critic",
            "coverage",
            "budget",
            "prompts",
            "cost_usd",
        ]
        for field in hidden_fields:
            assert field not in serialized, f"Hidden field '{field}' leaked in turn response"

    def test_v2_response_schemas_use_extra_forbid(self):
        """All V2 response schemas use extra=forbid to prevent accidental field addition."""
        schemas = [
            V2SessionResponse,
            V2SessionListItem,
            V2SessionListResponse,
            V2TurnResponse,
            V2AudioTurnResponse,
            V2PTTStartResponse,
        ]
        for schema in schemas:
            assert schema.model_config.get("extra") == "forbid", (
                f"{schema.__name__} must use extra=forbid"
            )

    def test_v2_request_schemas_use_extra_forbid(self):
        """All V2 request schemas use extra=forbid to reject hidden state injection."""
        schemas = [
            V2CreateInterviewRequest,
            V2SubmitTurnRequest,
            V2AudioTurnRequest,
            V2PTTStartRequest,
        ]
        for schema in schemas:
            assert schema.model_config.get("extra") == "forbid", (
                f"{schema.__name__} must use extra=forbid"
            )


# ---------------------------------------------------------------------------
# Error contracts
# ---------------------------------------------------------------------------


class TestV2ErrorContracts:
    """V2 errors follow the existing error schema: {code, message}."""

    def test_v2_disabled_error_schema(self, client, monkeypatch):
        monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "false")
        from app.config import get_settings
        get_settings.cache_clear()
        resp = client.post("/api/v2/sessions", json={"role": "pm"})
        assert resp.status_code == 403
        body = resp.json()
        assert "code" in body
        assert "message" in body
        assert body["code"] == "v2_not_enabled"
        assert isinstance(body["message"], str)
        get_settings.cache_clear()

    def test_invalid_request_returns_422(self, client):
        """Pydantic validation errors produce 422 with standard FastAPI format."""
        resp = client.post("/api/v2/sessions", json={"depth": "invalid_depth"})
        assert resp.status_code == 422

    def test_not_found_returns_404(self, client):
        """Session not found returns 404 with error schema."""
        # When V2 is disabled, this is 403; test with V2 enabled
        from app.config import get_settings

        get_settings.cache_clear()
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        try:
            from app.deps import current_user_id
            from app.main import app

            app.dependency_overrides[current_user_id] = lambda: TEST_USER_ID
            with TestClient(app) as c:
                resp = c.get("/api/v2/sessions/nonexistent")
                assert resp.status_code == 404
                body = resp.json()
                assert "code" in body
                assert body["code"] == "not_found"
            app.dependency_overrides.clear()
        finally:
            os.environ.pop("AIC_V2_ENGINE_ENABLED", None)
            get_settings.cache_clear()

    def test_no_stack_trace_in_error_response(self, client):
        """Error responses must never contain stack traces or internal details."""
        resp = client.post("/api/v2/sessions", json={"role": "pm"})
        body = resp.json()
        serialized = str(body)
        assert "traceback" not in serialized.lower()
        assert "stack" not in serialized.lower()
        assert 'File "' not in serialized


# ---------------------------------------------------------------------------
# Schema contract validation
# ---------------------------------------------------------------------------


class TestV2SchemaContracts:
    """Validate that V2 schemas enforce their contracts."""

    def test_create_interview_request_valid(self):
        req = V2CreateInterviewRequest(role="pm", depth="short", modality="voice")
        assert req.role == "pm"
        assert req.depth == "short"
        assert req.modality == "voice"

    def test_create_interview_request_defaults(self):
        req = V2CreateInterviewRequest()
        assert req.role == "pm"
        assert req.mode == "standard"
        assert req.depth == "medium"
        assert req.starting_difficulty == "standard"
        assert req.modality == "text"

    def test_submit_turn_request_valid(self):
        req = V2SubmitTurnRequest(answer_text="My answer")
        assert req.answer_text == "My answer"
        assert req.client_turn_id is None

    def test_submit_turn_request_empty_allowed_for_bootstrap(self):
        """Empty answer_text is the opening-question bootstrap sentinel; the
        schema must accept it. Blank answers mid-interview are handled downstream
        by TurnController (abstain), not rejected at the schema."""
        req = V2SubmitTurnRequest(answer_text="")
        assert req.answer_text == ""

    def test_submit_turn_request_rejects_hidden_state(self):
        with pytest.raises(ValidationError):
            V2SubmitTurnRequest(
                answer_text="answer",
                coverage={"x": "y"},  # type: ignore[arg-type]
            )

    def test_session_response_serialization(self):
        from datetime import datetime

        resp = V2SessionResponse(
            id="test-id",
            status="in_progress",
            mode="standard",
            role="pm",
            depth="medium",
            difficulty_label="standard",
            modality="text",
            target_duration_minutes=30,
            current_turn_index=0,
            total_turns_completed=0,
            max_turns=12,
            created_at=datetime.utcnow(),
        )
        serialized = resp.model_dump_json()
        assert "test-id" in serialized
        assert "in_progress" in serialized
        # Must not contain internal fields
        assert "difficulty_vector" not in serialized
        assert "blueprint" not in serialized

    def test_sse_event_schemas_valid(self):
        """All SSE event schemas can be instantiated."""
        events = [
            V2SSEStatusEvent(session_id="s1", status="ok"),
            V2SSESessionCreatedEvent(
                session_id="s1",
                role="pm",
                mode="standard",
                depth="medium",
                target_turns=6,
                first_question="Q1",
            ),
            V2SSETurnStartedEvent(session_id="s1", turn_index=0),
            V2SSEQuestionGeneratingEvent(session_id="s1", turn_index=0),
            V2SSEQuestionTokenEvent(
                session_id="s1", token="hello", turn_index=0, accumulated_text="hello"
            ),
            V2SSEQuestionCompleteEvent(session_id="s1", turn_index=0, question_text="Q1?"),
            V2SSEQuestionFallbackEvent(
                session_id="s1",
                turn_index=0,
                question_text="Q1?",
                fallback_reason="validation_failed",
            ),
            V2SSETurnCompletedEvent(
                session_id="s1",
                turn_index=0,
                turn_type="main",
                question_text="Q1?",
                answer_text="A1",
            ),
            V2SSETerminationWarningEvent(
                session_id="s1", reason="budget", estimated_turns_remaining=2, message="Almost done"
            ),
            V2SSETerminationFinalEvent(
                session_id="s1",
                reason="evidence_sufficient",
                final_turn_index=5,
                total_turns=6,
                termination_summary="Good session",
            ),
            V2SSEErrorEvent(session_id="s1", error_code="test_error", message="Test error"),
        ]
        for event in events:
            serialized = event.model_dump_json()
            assert "event" in serialized
            assert "session_id" in serialized
            # No hidden state in SSE events
            assert "difficulty_vector" not in serialized
            assert "planner" not in serialized
            assert "blueprint" not in serialized


# ---------------------------------------------------------------------------
# V1 preservation
# ---------------------------------------------------------------------------


class TestV1Preservation:
    """V1 endpoints remain unchanged and functional."""

    def test_v1_create_session_unchanged(self, client):
        resp = client.post("/api/sessions", json={"role": "pm", "target_turns": 5})
        assert resp.status_code == 201
        body = resp.json()
        assert body["role"] == "pm"
        assert body["target_turns"] == 5
        assert "depth" not in body  # V1 doesn't have depth
        assert "modality" not in body  # V1 doesn't have modality

    def test_v1_submit_answer_unchanged(self, client):
        create_resp = client.post("/api/sessions", json={"role": "pm", "target_turns": 5})
        session_id = create_resp.json()["id"]
        resp = client.post(
            f"/api/sessions/{session_id}/turns",
            json={"answer_text": LONG_ANSWER},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "session" in body
        assert "next_turn" in body
        assert "finished" in body

    def test_v1_session_list_unchanged(self, client):
        client.post("/api/sessions", json={"role": "pm", "target_turns": 5})
        resp = client.get("/api/sessions")
        assert resp.status_code == 200
        body = resp.json()
        assert "items" in body

    def test_v2_disabled_does_not_affect_v1(self, client):
        """V1 works regardless of V2 flag state."""
        # V2 is disabled by default
        resp = client.post("/api/sessions", json={"role": "pm", "target_turns": 5})
        assert resp.status_code == 201


# ---------------------------------------------------------------------------
# Phase 4.1 — Difficulty Initialization Integration
# ---------------------------------------------------------------------------


class TestV2DifficultyInitialization:
    """Verify difficulty vector is initialized and stored on V2 session creation."""

    @pytest.fixture()
    def v2_client(self, db, provider, monkeypatch):
        """TestClient with V2 engine enabled."""
        monkeypatch.setenv("AIC_V2_ENGINE_ENABLED", "true")
        from app.config import get_settings

        get_settings.cache_clear()

        from app.deps import current_user_id, get_db, get_provider
        from app.main import app

        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_provider] = lambda: provider
        app.dependency_overrides[current_user_id] = lambda: TEST_USER_ID

        with TestClient(app) as c:
            yield c
        app.dependency_overrides.clear()
        get_settings.cache_clear()

    @pytest.mark.parametrize("difficulty", ["beginner", "standard", "hard", "expert"])
    def test_difficulty_vector_stored_in_db(self, v2_client, db, difficulty):
        """Session.difficulty_vector is populated in the database."""
        resp = v2_client.post(
            "/api/v2/sessions",
            json={"role": "pm", "starting_difficulty": difficulty},
        )
        assert resp.status_code == 201
        session_id = resp.json()["id"]

        from app.models.session import InterviewSession

        session = db.query(InterviewSession).filter_by(id=session_id).one()
        assert session.difficulty_vector is not None
        assert isinstance(session.difficulty_vector, dict)
        # All 7 dimensions present
        expected_dims = [
            "conceptual_difficulty",
            "ambiguity",
            "analytical_reasoning",
            "technical_depth",
            "tradeoff_complexity",
            "pressure",
            "communication_demand",
        ]
        for dim in expected_dims:
            assert dim in session.difficulty_vector, f"Missing dimension: {dim}"
        assert "overall_level" in session.difficulty_vector
        # All dimension values in [0, 1]
        for dim in expected_dims:
            val = session.difficulty_vector[dim]
            assert 0.0 <= val <= 1.0, f"{dim}={val} out of bounds"

    def test_beginner_vector_values_low(self, v2_client, db):
        """Beginner session gets a low-difficulty vector."""
        resp = v2_client.post(
            "/api/v2/sessions",
            json={"role": "pm", "starting_difficulty": "beginner"},
        )
        session_id = resp.json()["id"]
        from app.models.session import InterviewSession

        session = db.query(InterviewSession).filter_by(id=session_id).one()
        vec = session.difficulty_vector
        assert vec["overall_level"] == 1
        for dim in ["conceptual_difficulty", "ambiguity", "analytical_reasoning",
                    "technical_depth", "tradeoff_complexity", "pressure",
                    "communication_demand"]:
            assert vec[dim] < 0.5, f"Beginner {dim}={vec[dim]} too high"

    def test_expert_vector_values_high(self, v2_client, db):
        """Expert session gets a high-difficulty vector."""
        resp = v2_client.post(
            "/api/v2/sessions",
            json={"role": "pm", "starting_difficulty": "expert"},
        )
        session_id = resp.json()["id"]
        from app.models.session import InterviewSession

        session = db.query(InterviewSession).filter_by(id=session_id).one()
        vec = session.difficulty_vector
        assert vec["overall_level"] == 4
        for dim in ["conceptual_difficulty", "ambiguity", "analytical_reasoning",
                    "technical_depth", "tradeoff_complexity", "pressure",
                    "communication_demand"]:
            assert vec[dim] > 0.5, f"Expert {dim}={vec[dim]} too low"

    def test_default_standard_vector_stored(self, v2_client, db):
        """Default (standard) difficulty still gets a vector."""
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm"})
        assert resp.status_code == 201
        session_id = resp.json()["id"]
        from app.models.session import InterviewSession

        session = db.query(InterviewSession).filter_by(id=session_id).one()
        assert session.difficulty_vector is not None
        assert session.difficulty_vector["overall_level"] == 2

    def test_difficulty_vector_not_in_api_response(self, v2_client):
        """Raw difficulty vector must not appear in the public API response."""
        resp = v2_client.post(
            "/api/v2/sessions",
            json={"role": "pm", "starting_difficulty": "hard"},
        )
        body = resp.json()
        serialized = str(body)
        assert "difficulty_vector" not in serialized
        assert "conceptual_difficulty" not in serialized
        assert "analytical_reasoning" not in serialized
        # But difficulty_label is present
        assert body["difficulty_label"] == "hard"

    def test_difficulty_vector_deterministic_across_creations(self, v2_client, db):
        """Same difficulty produces identical vectors across sessions."""
        ids = []
        for _ in range(3):
            resp = v2_client.post(
                "/api/v2/sessions",
                json={"role": "pm", "starting_difficulty": "hard"},
            )
            ids.append(resp.json()["id"])

        from app.models.session import InterviewSession

        vectors = []
        for sid in ids:
            session = db.query(InterviewSession).filter_by(id=sid).one()
            vectors.append(session.difficulty_vector)
        assert all(v == vectors[0] for v in vectors)

    def test_v1_session_no_difficulty_vector(self, client, db):
        """V1 sessions are not affected by V2 difficulty initialization."""
        resp = client.post("/api/sessions", json={"role": "pm", "target_turns": 5})
        assert resp.status_code == 201
        session_id = resp.json()["id"]
        from app.models.session import InterviewSession

        session = db.query(InterviewSession).filter_by(id=session_id).one()
        assert session.difficulty_vector is None


class TestV2CompletionAndEvaluationContracts:
    """V2 Session Completion, Evaluation, and Termination Context."""

    def test_v2_session_includes_termination_reason(self, v2_client, db):
        """V2 session response carries termination_reason field."""
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm"})
        assert resp.status_code == 201
        session_id = resp.json()["id"]

        from app.models.session import InterviewSession
        session = db.query(InterviewSession).filter_by(id=session_id).one()
        session.termination_reason = "evidence_sufficient"
        db.commit()

        get_resp = v2_client.get(f"/api/v2/sessions/{session_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["termination_reason"] == "evidence_sufficient"

    def test_v2_complete_and_get_evaluation(self, v2_client, db):
        """V2 session completion enqueues evaluation job and get_evaluation returns report."""
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm"})
        assert resp.status_code == 201
        session_id = resp.json()["id"]

        from app.models.enums import SessionStatus
        from app.models.evaluation import EvaluationJob, EvaluationResult
        from app.models.session import InterviewSession

        session = db.query(InterviewSession).filter_by(id=session_id).one()
        session.status = SessionStatus.COMPLETED
        session.termination_reason = "evidence_sufficient"
        db.commit()

        # Complete endpoint triggers evaluation
        comp_resp = v2_client.post(f"/api/v2/sessions/{session_id}/complete")
        assert comp_resp.status_code == 200
        assert comp_resp.json()["status"] == SessionStatus.COMPLETED

        # Verify job was created
        job = db.query(EvaluationJob).filter_by(session_id=session_id).first()
        assert job is not None

        # Simulate succeeded job with results
        job.status = "succeeded"
        job.progress = 100
        db.query(EvaluationResult).filter_by(session_id=session_id).delete()
        res = EvaluationResult(
            session_id=session_id,
            user_id=session.user_id,
            dimension="Product Sense",
            score=4,
            confidence="high",
            abstained=False,
            rationale="Clear user persona and segmentation.",
            evidence=[{"quote": "seniors need accessibility", "turn_id": "t1", "verified": True}],
        )
        db.add(res)
        db.commit()

        # Query evaluation
        eval_resp = v2_client.get(f"/api/v2/sessions/{session_id}/evaluation")
        assert eval_resp.status_code == 200
        eval_data = eval_resp.json()
        assert eval_data["status"] == "succeeded"
        assert eval_data["progress"] == 100
        assert len(eval_data["results"]) == 1
        assert eval_data["results"][0]["dimension"] == "Product Sense"
        assert eval_data["results"][0]["score"] == 4
        assert eval_data["results"][0]["evidence"][0]["verified"] is True

