"""V2 Runtime Budget Update Service.

Phase 4.3.2 — Runtime Budget Updates.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy.orm import Session as DBSession

from app.models.session import InterviewSession, SessionState
from app.schemas.interview_budget import (
    InterviewBudget,
    initialize_budget_state,
)

logger = logging.getLogger(__name__)


def compute_runtime_budget(
    *,
    session: InterviewSession,
    answered_count: int,
) -> InterviewBudget:
    """Compute current InterviewBudget from session fields."""
    # Start from the persisted budget_state if available, else from depth
    budget_state = _load_persisted_budget(session)
    budget = InterviewBudget.model_validate(budget_state)

    # Set elapsed turns from the actual answered count
    budget.elapsed_turns = answered_count

    # Compute elapsed time from wall clock
    if session.started_at is not None:
        now = datetime.now(UTC).replace(tzinfo=None)
        elapsed = now - session.started_at
        budget.elapsed_minutes = max(0.0, elapsed.total_seconds() / 60.0)

    # Apply paused time
    budget.paused_minutes = (session.paused_seconds or 0) / 60.0

    # Session-level safety_max_turns authority takes precedence
    if session.safety_max_turns is not None:
        budget.safety_max_turns = session.safety_max_turns

    return budget


def update_budget_after_turn(
    db: DBSession,
    session: InterviewSession,
    answered_count: int,
) -> InterviewBudget:
    """Update budget after a completed V2 turn and persist to plan JSON."""
    budget = compute_runtime_budget(session=session, answered_count=answered_count)

    # Serialize to the persisted dict, stripping internal safety_max_turns
    updated_state = budget.model_dump()
    updated_state.pop("safety_max_turns", None)

    # Persist through the existing interview_plan JSON path.
    # Reassign the entire dict to ensure SQLAlchemy detects the mutation
    # on JSON columns (in-place dict updates may not trigger dirty tracking).
    state_row = db.get(SessionState, session.id)
    if state_row is None:
        logger.warning(
            "No SessionState for session %s during budget update", session.id
        )
        return budget

    plan = dict(state_row.interview_plan) if state_row.interview_plan else {}
    plan["budget_state"] = updated_state
    state_row.interview_plan = plan

    logger.info(
        "Budget updated session=%s elapsed_min=%.1f elapsed_turns=%d "
        "remaining_min=%.1f remaining_turns=%d",
        session.id,
        budget.elapsed_minutes,
        budget.elapsed_turns,
        budget.remaining_minutes,
        budget.remaining_turns,
    )

    return budget


def load_runtime_budget(session: InterviewSession) -> InterviewBudget:
    """Load current runtime budget from persisted state."""
    budget_state = _load_persisted_budget(session)
    budget = InterviewBudget.model_validate(budget_state)

    # Session-level safety_max_turns authority
    if session.safety_max_turns is not None:
        budget.safety_max_turns = session.safety_max_turns

    # Apply paused time from session
    budget.paused_minutes = (session.paused_seconds or 0) / 60.0

    return budget


def _load_persisted_budget(session: InterviewSession) -> dict:
    """Load the budget_state dict from session_state.interview_plan.

    Falls back to initialize_budget_state(depth) if not present.
    """
    if session.state and session.state.interview_plan:
        persisted = session.state.interview_plan.get("budget_state")
        if persisted is not None:
            return dict(persisted)  # defensive copy

    # Fallback: create from depth
    return initialize_budget_state(
        session.depth if session.depth else "medium"  # type: ignore[arg-type]
    )
