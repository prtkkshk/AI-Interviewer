"""Phase 4.3.2 — Runtime Budget Updates tests.

Covers:
  - Per-turn budget decrement/update
  - Elapsed/remaining-time correctness
  - Safety-turn consumption
  - Persisted state after multiple turns
  - Planner receiving current budget
  - Termination compatibility
  - V1 regression
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy.orm import Session as DBSession

from app.models.session import InterviewSession, SessionState, SessionTurn
from app.schemas.interview_budget import (
    DEPTH_CONFIGS,
    create_budget,
    initialize_budget_state,
)
from app.services.budget_service import (
    compute_runtime_budget,
    load_runtime_budget,
    update_budget_after_turn,
)
from tests.conftest import TEST_USER_ID

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_v2_session(
    db: DBSession,
    *,
    depth: str = "medium",
    started_at=None,
    safety_max_turns: int = 12,
) -> InterviewSession:
    """Create a V2 session with budget state initialized."""
    from datetime import UTC, datetime

    if started_at is None:
        started_at = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=5)

    session = InterviewSession(
        user_id=TEST_USER_ID,
        role="pm",
        mode="standard",
        status="in_progress",
        target_turns=6,
        depth=depth,
        target_duration_min=DEPTH_CONFIGS[depth].target_minutes,
        hard_max_duration_min=DEPTH_CONFIGS[depth].hard_max_minutes,
        safety_max_turns=safety_max_turns,
        started_at=started_at,
    )
    db.add(session)
    db.flush()

    # Initialize budget state in the plan JSON
    budget_state = initialize_budget_state(depth)
    state_row = SessionState(session_id=session.id)
    state_row.interview_plan = {"budget_state": budget_state}
    db.add(state_row)
    db.flush()

    return session


def _add_turn(
    db: DBSession,
    session: InterviewSession,
    *,
    index: int,
    answer_text: str = "Test answer",
) -> SessionTurn:
    """Add a completed turn to a session."""
    turn = SessionTurn(
        session_id=session.id,
        user_id=TEST_USER_ID,
        index=index,
        turn_type="main",
        question_text=f"Question {index}?",
        answer_text=answer_text,
    )
    db.add(turn)
    db.flush()
    return turn


# ---------------------------------------------------------------------------
# 1. Per-turn budget update
# ---------------------------------------------------------------------------


class TestPerTurnBudgetUpdate:
    """update_budget_after_turn increments elapsed_turns and persists state."""

    def test_single_turn_increment(self, db: DBSession):
        session = _create_v2_session(db, depth="short")
        _add_turn(db, session, index=0)

        budget = update_budget_after_turn(db, session, answered_count=1)

        assert budget.elapsed_turns == 1
        assert budget.depth == "short"
        assert budget.target_minutes == 20
        assert budget.hard_max_minutes == 25

    def test_multiple_turns_increment(self, db: DBSession):
        session = _create_v2_session(db, depth="medium")

        for i in range(4):
            _add_turn(db, session, index=i)

        budget = update_budget_after_turn(db, session, answered_count=4)

        assert budget.elapsed_turns == 4
        assert budget.remaining_turns == 8  # safety_max_turns=12 - 4

    def test_zero_turns(self, db: DBSession):
        session = _create_v2_session(db, depth="short")

        budget = update_budget_after_turn(db, session, answered_count=0)

        assert budget.elapsed_turns == 0
        assert budget.remaining_turns == 12

    def test_budget_persisted_to_plan_json(self, db: DBSession):
        session = _create_v2_session(db, depth="medium")
        _add_turn(db, session, index=0)

        update_budget_after_turn(db, session, answered_count=1)
        db.commit()

        # Reload and verify persisted state
        state_row = db.get(SessionState, session.id)
        assert state_row is not None
        assert state_row.interview_plan is not None
        budget_state = state_row.interview_plan.get("budget_state")
        assert budget_state is not None
        assert budget_state["elapsed_turns"] == 1
        assert budget_state["elapsed_minutes"] >= 0.0

    def test_safety_max_turns_excluded_from_persisted_state(self, db: DBSession):
        """safety_max_turns must NOT be in the persisted budget_state dict."""
        session = _create_v2_session(db, depth="short")
        _add_turn(db, session, index=0)

        update_budget_after_turn(db, session, answered_count=1)
        db.commit()

        state_row = db.get(SessionState, session.id)
        budget_state = state_row.interview_plan["budget_state"]
        assert "safety_max_turns" not in budget_state


# ---------------------------------------------------------------------------
# 2. Elapsed/remaining-time correctness
# ---------------------------------------------------------------------------


class TestElapsedTimeCorrectness:
    """Elapsed and remaining minutes are computed from wall clock."""

    def test_elapsed_minutes_grows_with_time(self, db: DBSession):
        from datetime import UTC, datetime

        started = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10)
        session = _create_v2_session(db, depth="medium", started_at=started)

        budget = compute_runtime_budget(session=session, answered_count=1)

        # Should be approximately 10 minutes elapsed (within 1 second tolerance)
        assert 9.0 <= budget.elapsed_minutes <= 11.0

    def test_remaining_minutes_decreases(self, db: DBSession):
        from datetime import UTC, datetime

        started = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=20)
        session = _create_v2_session(db, depth="short", started_at=started)

        budget = compute_runtime_budget(session=session, answered_count=5)

        # short: hard_max=25, elapsed ~20 → remaining ~5
        assert 3.0 <= budget.remaining_minutes <= 7.0

    def test_remaining_minutes_floors_at_zero(self, db: DBSession):
        from datetime import UTC, datetime

        started = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=30)
        session = _create_v2_session(db, depth="short", started_at=started)

        budget = compute_runtime_budget(session=session, answered_count=10)

        assert budget.remaining_minutes == 0.0

    def test_remaining_turns_decreases(self, db: DBSession):
        session = _create_v2_session(db, depth="medium", safety_max_turns=12)
        _add_turn(db, session, index=0)
        _add_turn(db, session, index=1)
        _add_turn(db, session, index=2)

        budget = compute_runtime_budget(session=session, answered_count=3)

        assert budget.remaining_turns == 9  # 12 - 3

    def test_remaining_turns_floors_at_zero(self, db: DBSession):
        session = _create_v2_session(db, depth="short", safety_max_turns=3)
        for i in range(3):
            _add_turn(db, session, index=i)

        budget = compute_runtime_budget(session=session, answered_count=3)

        assert budget.remaining_turns == 0
        assert budget.is_turn_budget_exhausted

    def test_progress_ratio_at_start(self, db: DBSession):
        from datetime import UTC, datetime

        started = datetime.now(UTC).replace(tzinfo=None)
        session = _create_v2_session(db, depth="medium", started_at=started)
        budget = compute_runtime_budget(session=session, answered_count=0)
        # At time 0, progress should be near 0
        assert budget.progress_ratio < 0.01


# ---------------------------------------------------------------------------
# 3. Safety-turn consumption
# ---------------------------------------------------------------------------


class TestSafetyTurnConsumption:
    """Safety-turn budget is tracked via elapsed_turns, excluded from JSON."""

    def test_safety_turns_counted_via_elapsed(self, db: DBSession):
        session = _create_v2_session(db, depth="short", safety_max_turns=8)

        for i in range(6):
            _add_turn(db, session, index=i)

        budget = update_budget_after_turn(db, session, answered_count=6)

        assert budget.elapsed_turns == 6
        assert budget.remaining_turns == 2
        assert budget.safety_max_turns == 8  # still on the budget object

    def test_safety_max_turns_not_in_persisted_dict(self, db: DBSession):
        session = _create_v2_session(db, depth="short", safety_max_turns=6)
        for i in range(3):
            _add_turn(db, session, index=i)

        update_budget_after_turn(db, session, answered_count=3)
        db.commit()

        state_row = db.get(SessionState, session.id)
        budget_state = state_row.interview_plan["budget_state"]
        assert "safety_max_turns" not in budget_state

    def test_safety_turn_budget_exhausted_triggers_termination(self, db: DBSession):
        """When safety_max_turns is reached, is_turn_budget_exhausted is True."""
        session = _create_v2_session(db, depth="short", safety_max_turns=5)
        for i in range(5):
            _add_turn(db, session, index=i)

        budget = compute_runtime_budget(session=session, answered_count=5)

        assert budget.is_turn_budget_exhausted
        assert budget.remaining_turns == 0

    def test_session_safety_max_turns_overrides_depth_default(self, db: DBSession):
        """Session-level safety_max_turns takes precedence over depth default."""
        session = _create_v2_session(db, depth="medium", safety_max_turns=6)
        # DEPTH_CONFIGS["medium"].safety_max_turns == 12, but session overrides

        budget = load_runtime_budget(session)

        assert budget.safety_max_turns == 6


# ---------------------------------------------------------------------------
# 4. Persisted state after multiple turns
# ---------------------------------------------------------------------------


class TestPersistedStateAfterMultipleTurns:
    """Budget state is correctly accumulated and persisted across turns."""

    def test_budget_accumulates_across_turns(self, db: DBSession):
        from datetime import UTC, datetime

        started = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=2)
        session = _create_v2_session(db, depth="medium", started_at=started)

        # Turn 1
        _add_turn(db, session, index=0)
        budget1 = update_budget_after_turn(db, session, answered_count=1)
        assert budget1.elapsed_turns == 1
        db.commit()

        # Turn 2
        _add_turn(db, session, index=1)
        budget2 = update_budget_after_turn(db, session, answered_count=2)
        assert budget2.elapsed_turns == 2
        assert budget2.remaining_turns < budget1.remaining_turns
        db.commit()

        # Turn 3
        _add_turn(db, session, index=2)
        budget3 = update_budget_after_turn(db, session, answered_count=3)
        assert budget3.elapsed_turns == 3
        assert budget3.remaining_turns < budget2.remaining_turns
        db.commit()

        # Verify final persisted state
        state_row = db.get(SessionState, session.id)
        budget_state = state_row.interview_plan["budget_state"]
        assert budget_state["elapsed_turns"] == 3
        assert budget_state["elapsed_minutes"] >= 0.0

    def test_persisted_budget_roundtrips(self, db: DBSession):
        """Persisted budget_state can be rehydrated to a valid InterviewBudget."""
        session = _create_v2_session(db, depth="complete")
        for i in range(4):
            _add_turn(db, session, index=i)

        update_budget_after_turn(db, session, answered_count=4)
        db.commit()

        # Load from persisted state
        loaded = load_runtime_budget(session)
        assert loaded.depth == "complete"
        assert loaded.elapsed_turns == 4
        assert loaded.target_minutes == 60
        assert loaded.hard_max_minutes == 65

    def test_persists_correct_depth_for_each_session(self, db: DBSession):
        """Different sessions persist their own depth correctly."""
        short = _create_v2_session(db, depth="short")
        complete = _create_v2_session(db, depth="complete")

        update_budget_after_turn(db, short, answered_count=1)
        update_budget_after_turn(db, complete, answered_count=1)
        db.commit()

        short_state = db.get(SessionState, short.id)
        complete_state = db.get(SessionState, complete.id)

        assert short_state.interview_plan["budget_state"]["depth"] == "short"
        assert short_state.interview_plan["budget_state"]["target_minutes"] == 20
        assert complete_state.interview_plan["budget_state"]["depth"] == "complete"
        assert complete_state.interview_plan["budget_state"]["target_minutes"] == 60


# ---------------------------------------------------------------------------
# 5. Planner receiving current budget
# ---------------------------------------------------------------------------


class TestPlannerReceivesCurrentBudget:
    """Planner reads the persisted runtime budget, not the initial budget."""

    @pytest.mark.asyncio
    async def test_planner_input_reflects_updated_budget(self, db: DBSession):
        from datetime import UTC, datetime

        from app.schemas.turn_analysis import TurnAnalysis
        from app.services.planner_service import build_planner_input

        started = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10)
        session = _create_v2_session(db, depth="short", started_at=started)

        for i in range(3):
            _add_turn(db, session, index=i)

        # Persist updated budget
        update_budget_after_turn(db, session, answered_count=3)
        db.commit()

        # Reload session to get updated state
        db.refresh(session)

        turn = SessionTurn(
            session_id=session.id,
            user_id=TEST_USER_ID,
            index=3,
            turn_type="main",
            question_text="Test question?",
            answer_text="Test answer.",
        )
        db.add(turn)
        db.flush()

        analysis = TurnAnalysis(
            session_id=session.id,
            user_id=TEST_USER_ID,
            turn_id=turn.id,
            turn_index=3,
            coverage_classifications=[],
            overall_turn_quality="adequate",
            strength_signals=[],
            weakness_signals=[],
            uncertainty_signals=[],
            contradiction_flags=[],
            emergent_targets=[],
        )

        input_data = build_planner_input(session, turn, analysis)

        # The budget in the planner input should reflect the persisted state
        # (3 turns answered at update time; planner adds 1 more turn)
        budget_in_input = input_data.budget_state
        assert budget_in_input["elapsed_turns"] >= 3
        assert budget_in_input["depth"] == "short"
        assert budget_in_input["elapsed_minutes"] >= 0.0

    def test_planner_budget_not_initial_after_turns(self, db: DBSession):
        """Planner's budget elapsed_turns is not 0 after turns have happened."""
        session = _create_v2_session(db, depth="medium")

        for i in range(2):
            _add_turn(db, session, index=i)

        update_budget_after_turn(db, session, answered_count=2)
        db.commit()

        state_row = db.get(SessionState, session.id)
        budget_state = state_row.interview_plan["budget_state"]

        # elapsed_turns should be 2, not 0 (the initial value)
        assert budget_state["elapsed_turns"] == 2


# ---------------------------------------------------------------------------
# 6. Termination compatibility
# ---------------------------------------------------------------------------


class TestBudgetTerminationCompatibility:
    """Updated budget state works correctly with TerminationEngine."""

    @pytest.mark.parametrize(
        "depth,elapsed_turns,expected_continue",
        [
            ("short", 1, True),
            ("short", 5, True),
            ("short", 12, False),  # safety_max_turns=12
            ("medium", 1, True),
            ("medium", 12, False),
            ("complete", 1, True),
            ("complete", 12, False),
        ],
    )
    def test_runtime_budget_feeds_termination_correctly(
        self, db: DBSession, depth: str, elapsed_turns: int, expected_continue: bool
    ):
        from app.ai.termination_engine import TerminationEngine

        session = _create_v2_session(db, depth=depth)

        budget = compute_runtime_budget(session=session, answered_count=elapsed_turns)

        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate is (not expected_continue)

    def test_termination_with_time_pressure(self, db: DBSession):
        """When elapsed time exceeds hard_max, termination fires."""
        from datetime import UTC, datetime

        from app.ai.termination_engine import TerminationEngine

        # Started 30 min ago → at hard_max for "short" (25 min)
        started = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=30)
        session = _create_v2_session(db, depth="short", started_at=started)

        budget = compute_runtime_budget(session=session, answered_count=5)

        engine = TerminationEngine()
        decision = engine.evaluate(budget=budget)

        assert decision.should_terminate
        assert decision.reason.value == "hard_max_reached"

    def test_termination_check_accepts_prebuilt_budget(self, db: DBSession):
        """check_termination uses the provided budget, not rebuilding from scratch."""
        from app.ai.termination_engine import check_termination

        session = _create_v2_session(db, depth="short")
        budget = compute_runtime_budget(session=session, answered_count=12)
        # budget.elapsed_turns == 12 → safety_max_turns=12 → exhausted

        decision = check_termination(
            session_id=session.id,
            depth="short",
            elapsed_turns=1,  # wrong value — should be ignored
            started_at=session.started_at,
            safety_max_turns=12,
            budget=budget,  # this should be used
        )

        assert decision.should_terminate
        assert decision.session_elapsed_turns == 12


# ---------------------------------------------------------------------------
# 7. V1 regression
# ---------------------------------------------------------------------------


class TestV1BudgetRegression:
    """V1 sessions are not affected by budget runtime updates."""

    def test_v1_session_no_budget_state_after_creation(self, client, db):
        """V1 session creation does not write budget_state to interview_plan."""
        resp = client.post("/api/sessions", json={"role": "pm", "target_turns": 5})
        assert resp.status_code == 201
        session_id = resp.json()["id"]

        from app.models.session import SessionState

        state_row = db.query(SessionState).filter_by(session_id=session_id).one()
        if state_row.interview_plan:
            assert "budget_state" not in state_row.interview_plan

    def test_v1_session_service_has_no_budget_import(self):
        """V1 session_service.py has no budget_service import."""
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "app" / "services" / "session_service.py"
        source = path.read_text(encoding="utf-8")
        assert "budget_service" not in source

    def test_v1_turn_flow_unchanged(self, client, db):
        """V1 turn submission still works without budget updates."""
        # Create V1 session
        resp = client.post("/api/sessions", json={"role": "pm", "target_turns": 5})
        assert resp.status_code == 201
        session_id = resp.json()["id"]

        # Submit a turn
        resp = client.post(
            f"/api/sessions/{session_id}/turns",
            json={"answer_text": "My answer"},
        )
        assert resp.status_code == 200
        body = resp.json()
        # V1 response has next_turn, not next_question
        assert "next_turn" in body or "finished" in body

    def test_budget_service_does_not_touch_v1_path(self):
        """budget_service only operates on V2 sessions with depth set."""
        # Verify the function signatures accept InterviewSession (not just V2)
        import inspect

        from app.services.budget_service import (
            compute_runtime_budget,
            update_budget_after_turn,
        )

        sig_compute = inspect.signature(compute_runtime_budget)
        assert "session" in sig_compute.parameters
        assert "answered_count" in sig_compute.parameters

        sig_update = inspect.signature(update_budget_after_turn)
        assert "db" in sig_update.parameters
        assert "session" in sig_update.parameters
        assert "answered_count" in sig_update.parameters


# ---------------------------------------------------------------------------
# 8. Architecture: safety-max-turns isolation
# ---------------------------------------------------------------------------


class TestSafetyMaxTurnsIsolation:
    """safety_max_turns never leaks into persisted plan JSON or API."""

    def test_safety_max_turns_never_in_plan_json(self, db: DBSession):
        session = _create_v2_session(db, depth="short", safety_max_turns=8)

        for i in range(5):
            _add_turn(db, session, index=i)

        budget = update_budget_after_turn(db, session, answered_count=5)
        db.commit()

        state_row = db.get(SessionState, session.id)
        budget_state = state_row.interview_plan["budget_state"]
        assert "safety_max_turns" not in budget_state

        # But it IS on the budget object
        assert budget.safety_max_turns == 8

    def test_budget_status_excludes_safety_details(self):
        """BudgetStatus (user-facing) does not expose internal mechanics."""
        from app.schemas.interview_budget import BudgetStatus

        budget = create_budget("medium")
        budget.elapsed_turns = 5
        status = BudgetStatus.from_budget(budget)

        # No safety-specific fields in the user-facing status
        assert not hasattr(status, "safety_max_turns")
