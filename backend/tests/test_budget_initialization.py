"""Phase 4.3.1 — Budget State Initialization tests.

Covers:
  - Short / Medium / Complete / Expert budget initialization
  - Correct target and hard-max durations
  - Safety-turn initialization (excluded from budget_state JSON)
  - Budget persisted in session_state.interview_plan on V2 session creation
  - Planner reads persisted budget_state (not just depth default)
  - V1 sessions are unaffected
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.schemas.interview_budget import (
    DEPTH_CONFIGS,
    InterviewBudget,
    get_depth_config,
    initialize_budget_state,
)
from tests.conftest import TEST_USER_ID

# ---------------------------------------------------------------------------
# 1. Pure helper: initialize_budget_state
# ---------------------------------------------------------------------------


class TestInitializeBudgetState:
    """initialize_budget_state produces the correct depth-derived dict."""

    def test_medium_default(self):
        state = initialize_budget_state("medium")
        assert state["depth"] == "medium"
        assert state["target_minutes"] == 30
        assert state["hard_max_minutes"] == 40
        assert state["elapsed_minutes"] == 0.0
        assert state["elapsed_turns"] == 0

    def test_short_depth(self):
        state = initialize_budget_state("short")
        assert state["depth"] == "short"
        assert state["target_minutes"] == 20
        assert state["hard_max_minutes"] == 25

    def test_complete_depth(self):
        state = initialize_budget_state("complete")
        assert state["depth"] == "complete"
        assert state["target_minutes"] == 60
        assert state["hard_max_minutes"] == 65

    def test_expert_depth(self):
        state = initialize_budget_state("expert")
        assert state["depth"] == "expert"
        assert state["target_minutes"] == 60
        assert state["hard_max_minutes"] == 65

    def test_safety_max_turns_excluded(self):
        """safety_max_turns must NOT be in the persisted budget_state dict."""
        state = initialize_budget_state("medium")
        assert "safety_max_turns" not in state

    def test_fresh_runtime_state(self):
        """Every call returns a fresh dict — no shared mutable state."""
        a = initialize_budget_state("medium")
        b = initialize_budget_state("medium")
        assert a is not b
        assert a == b

    @pytest.mark.parametrize(
        "depth,expected_target,expected_hard",
        [
            ("short", 20, 25),
            ("medium", 30, 40),
            ("complete", 60, 65),
            ("expert", 60, 65),
        ],
    )
    def test_locked_durations_match_depth_configs(
        self, depth: str, expected_target: int, expected_hard: int
    ):
        config = get_depth_config(depth)  # type: ignore[arg-type]
        state = initialize_budget_state(depth)  # type: ignore[arg-type]
        assert state["target_minutes"] == expected_target == config.target_minutes
        assert state["hard_max_minutes"] == expected_hard == config.hard_max_minutes

    def test_budget_state_rehydrates_to_valid_interview_budget(self):
        """Rehydrating the dict via InterviewBudget.model_validate round-trips."""
        state = initialize_budget_state("short")
        budget = InterviewBudget.model_validate(state)
        assert budget.depth == "short"
        assert budget.target_minutes == 20
        assert budget.hard_max_minutes == 25
        assert budget.safety_max_turns == 12  # default, since excluded from dict


# ---------------------------------------------------------------------------
# 2. V2 session creation persists budget_state
# ---------------------------------------------------------------------------


class TestV2SessionBudgetPersistence:
    """V2 sessions store budget_state in session_state.interview_plan."""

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

    @pytest.mark.parametrize("depth", ["short", "medium", "complete", "expert"])
    def test_budget_state_persisted_for_all_depths(self, v2_client, db, depth):
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm", "depth": depth})
        assert resp.status_code == 201
        session_id = resp.json()["id"]

        from app.models.session import SessionState

        state_row = db.query(SessionState).filter_by(session_id=session_id).one()
        assert state_row.interview_plan is not None
        budget_state = state_row.interview_plan.get("budget_state")
        assert budget_state is not None, f"budget_state missing for depth={depth}"

        config = DEPTH_CONFIGS[depth]
        assert budget_state["depth"] == depth
        assert budget_state["target_minutes"] == config.target_minutes
        assert budget_state["hard_max_minutes"] == config.hard_max_minutes

    def test_budget_state_safety_max_turns_excluded(self, v2_client, db):
        """safety_max_turns must NOT appear in the persisted budget_state."""
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm", "depth": "short"})
        assert resp.status_code == 201
        session_id = resp.json()["id"]

        from app.models.session import SessionState

        state_row = db.query(SessionState).filter_by(session_id=session_id).one()
        budget_state = state_row.interview_plan.get("budget_state")
        assert "safety_max_turns" not in budget_state

    def test_session_model_has_safety_max_turns_separately(self, v2_client, db):
        """safety_max_turns lives on InterviewSession, not in the plan JSON."""
        resp = v2_client.post("/api/v2/sessions", json={"role": "pm", "depth": "medium"})
        assert resp.status_code == 201
        session_id = resp.json()["id"]

        from app.models.session import InterviewSession

        session = db.query(InterviewSession).filter_by(id=session_id).one()
        assert session.safety_max_turns is not None
        assert session.safety_max_turns == 12


# ---------------------------------------------------------------------------
# 3. Planner reads persisted budget_state
# ---------------------------------------------------------------------------


class TestPlannerReadsPersistedBudget:
    """planner_service.build_planner_input uses the persisted budget_state."""

    @pytest.mark.asyncio
    async def test_planner_input_uses_persisted_budget(self, db, provider):
        """When budget_state is in the plan JSON, planner reads it instead of
        creating a fresh budget from depth alone."""
        from app.models.session import InterviewSession, SessionState, SessionTurn

        session = InterviewSession(
            user_id=TEST_USER_ID,
            role="pm",
            mode="standard",
            status="in_progress",
            target_turns=6,
            depth="short",
            target_duration_min=20,
            hard_max_duration_min=25,
            safety_max_turns=12,
        )
        db.add(session)
        db.flush()

        # Persist budget_state in the plan JSON
        from app.schemas.interview_budget import initialize_budget_state

        budget_state = initialize_budget_state("short")
        state_row = SessionState(session_id=session.id)
        state_row.interview_plan = {"budget_state": budget_state}
        db.add(state_row)
        db.flush()

        turn = SessionTurn(
            session_id=session.id,
            user_id=TEST_USER_ID,
            index=0,
            turn_type="main",
            question_text="Test question?",
            answer_text="Test answer.",
        )
        db.add(turn)
        db.flush()

        from app.schemas.turn_analysis import TurnAnalysis

        analysis = TurnAnalysis(
            session_id=session.id,
            user_id=TEST_USER_ID,
            turn_id=turn.id,
            turn_index=0,
            coverage_classifications=[],
            overall_turn_quality="adequate",
            strength_signals=[],
            weakness_signals=[],
            uncertainty_signals=[],
            contradiction_flags=[],
            emergent_targets=[],
        )

        from app.services.planner_service import build_planner_input

        input_data = build_planner_input(session, turn, analysis)

        # The budget_state in PlannerDecisionInput should reflect the persisted values
        budget_in_input = input_data.budget_state
        assert budget_in_input["depth"] == "short"
        assert budget_in_input["target_minutes"] == 20
        assert budget_in_input["hard_max_minutes"] == 25

    @pytest.mark.asyncio
    async def test_planner_input_falls_back_to_depth_when_no_persisted_state(
        self, db, provider
    ):
        """V1 sessions (no budget_state in plan) still get correct budget."""
        from app.models.session import InterviewSession, SessionTurn

        session = InterviewSession(
            user_id=TEST_USER_ID,
            role="pm",
            mode="standard",
            status="in_progress",
            target_turns=6,
            depth="medium",
        )
        db.add(session)
        db.flush()

        turn = SessionTurn(
            session_id=session.id,
            user_id=TEST_USER_ID,
            index=0,
            turn_type="main",
            question_text="Test question?",
            answer_text="Test answer.",
        )
        db.add(turn)
        db.flush()

        from app.schemas.turn_analysis import TurnAnalysis

        analysis = TurnAnalysis(
            session_id=session.id,
            user_id=TEST_USER_ID,
            turn_id=turn.id,
            turn_index=0,
            coverage_classifications=[],
            overall_turn_quality="adequate",
            strength_signals=[],
            weakness_signals=[],
            uncertainty_signals=[],
            contradiction_flags=[],
            emergent_targets=[],
        )

        from app.services.planner_service import build_planner_input

        input_data = build_planner_input(session, turn, analysis)

        budget_in_input = input_data.budget_state
        assert budget_in_input["depth"] == "medium"
        assert budget_in_input["target_minutes"] == 30
        assert budget_in_input["hard_max_minutes"] == 40


# ---------------------------------------------------------------------------
# 4. V1 regression
# ---------------------------------------------------------------------------


class TestV1BudgetRegression:
    """V1 sessions are not affected by budget initialization."""

    def test_v1_session_no_budget_state_in_plan(self, client, db):
        """V1 session creation does not write budget_state to interview_plan."""
        resp = client.post("/api/sessions", json={"role": "pm", "target_turns": 5})
        assert resp.status_code == 201
        session_id = resp.json()["id"]

        from app.models.session import SessionState

        state_row = db.query(SessionState).filter_by(session_id=session_id).one()
        # V1 may have interview_plan from coverage init, but no budget_state
        if state_row.interview_plan:
            assert "budget_state" not in state_row.interview_plan

    def test_v1_session_no_depth_field(self, client, db):
        """V1 sessions have no depth field."""
        resp = client.post("/api/sessions", json={"role": "pm", "target_turns": 5})
        assert resp.status_code == 201
        body = resp.json()
        assert "depth" not in body

    def test_v1_session_service_unchanged(self):
        """V1 session_service.create_session has no budget import."""
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "app" / "services" / "session_service.py"
        source = path.read_text(encoding="utf-8")
        assert "initialize_budget_state" not in source
        assert "interview_budget" not in source


# ---------------------------------------------------------------------------
# 5. TerminationEngine compatibility
# ---------------------------------------------------------------------------


class TestBudgetTerminationCompat:
    """Budget state initialized from depth works with TerminationEngine."""

    @pytest.mark.parametrize(
        "depth,elapsed_minutes,expected_terminate",
        [
            ("short", 20.0, False),  # at target, advisory only
            ("short", 25.0, True),  # at hard max
            ("medium", 30.0, False),  # at target
            ("medium", 40.0, True),  # at hard max
            ("complete", 60.0, False),  # at target
            ("complete", 65.0, True),  # at hard max
        ],
    )
    def test_budget_from_initialized_state_feeds_termination(
        self, depth, elapsed_minutes, expected_terminate
    ):
        from app.ai.termination_engine import TerminationEngine

        state = initialize_budget_state(depth)  # type: ignore[arg-type]
        # Add safety_max_turns (excluded from persisted JSON, but present on session)
        state["safety_max_turns"] = DEPTH_CONFIGS[depth].safety_max_turns
        budget = InterviewBudget.model_validate(state)
        budget.elapsed_minutes = elapsed_minutes

        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is expected_terminate
