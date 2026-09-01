"""InterviewPlanner service layer.

High-level service that:
1. Builds PlannerDecisionInput from session context.
2. Calls the InterviewPlanner.
3. Returns the result for downstream consumers (DynamicInterviewer, V2 API).
4. Optionally persists the decision in the existing interview_plan JSON.

Framework-free by rule: no FastAPI imports here.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session as DBSession

from app.ai.interview_planner import plan_next_investigation
from app.ai.provider import LLMProvider
from app.models.session import InterviewSession, SessionState, SessionTurn
from app.schemas.interview_budget import InterviewBudget, create_budget
from app.schemas.interview_plan import InterviewPlanState
from app.schemas.planner_decision import PlannerDecision, PlannerDecisionInput
from app.schemas.turn_analysis import TurnAnalysis

logger = logging.getLogger(__name__)


def build_planner_input(
    session: InterviewSession,
    answered_turn: SessionTurn,
    analysis: TurnAnalysis,
    *,
    budget: InterviewBudget | None = None,
    plan: InterviewPlanState | None = None,
) -> PlannerDecisionInput:
    """Build a PlannerDecisionInput from session context.

    This extracts only what the planner needs — no hidden state, no
    pushback state, no scenario root cause, no evaluator context.
    """
    # Build budget from session V2 fields if not provided.
    # When a persisted budget_state exists in the plan JSON (4.3.1), prefer
    # it over the pure depth-based default so session-level timing overrides
    # (target_duration_min, hard_max_duration_min) are respected.
    if budget is None:
        persisted_budget: dict | None = None
        if session.state and session.state.interview_plan:
            persisted_budget = session.state.interview_plan.get("budget_state")

        if persisted_budget:
            # Rehydrate from persisted state, preserving the locked
            # depth-derived timing but not creating a fresh default.
            from app.schemas.interview_budget import InterviewBudget

            budget = InterviewBudget.model_validate(persisted_budget)
        else:
            # Fallback: V1 path or sessions created before 4.3.1
            budget = create_budget(
                depth=session.depth or "medium"  # type: ignore[arg-type]
            )

        budget.elapsed_turns = sum(1 for t in session.turns if t.answer_text)
        if session.started_at:
            from datetime import UTC, datetime

            now = datetime.now(UTC).replace(tzinfo=None)
            elapsed = now - session.started_at
            budget.elapsed_minutes = max(0.0, elapsed.total_seconds() / 60.0)

        # Session-level safety override takes precedence over budget defaults
        if session.safety_max_turns is not None:
            budget.safety_max_turns = session.safety_max_turns

    # Build plan from session state if not provided
    if plan is None:
        plan = _get_or_create_plan(session)

    # Serialize plan and analysis to dicts for the input schema
    plan_dict = plan.model_dump()
    analysis_dict = analysis.model_dump()
    budget_dict = budget.model_dump()

    # Build coverage state from plan
    coverage_state = {
        dim_id: {
            "status": cov.status.value if hasattr(cov.status, "value") else str(cov.status),
            "turns": cov.turns,
        }
        for dim_id, cov in plan.coverage.items()
    }

    # Extract difficulty vector for planner input (only float dimensions)
    difficulty_vector_for_planner = None
    if session.difficulty_vector:
        try:
            from app.schemas.difficulty import DifficultyVector
            dv = DifficultyVector.model_validate(session.difficulty_vector)
            difficulty_vector_for_planner = dv.to_dict()
        except Exception:
            # If validation fails, try to filter to only float values
            difficulty_vector_for_planner = {
                k: v for k, v in session.difficulty_vector.items()
                if isinstance(v, (int, float))
            }

    return PlannerDecisionInput(
        session_id=session.id,
        current_turn_index=answered_turn.index,
        coverage_state=coverage_state,
        interview_plan=plan_dict,
        turn_analysis=analysis_dict,
        budget_state=budget_dict,
        role=session.role,
        mode=session.mode,
        difficulty_vector=difficulty_vector_for_planner,
    )


def _get_or_create_plan(session: InterviewSession) -> InterviewPlanState:
    """Get existing plan from session state or create a new one."""
    if session.state and session.state.interview_plan:
        try:
            return InterviewPlanState.model_validate(session.state.interview_plan)
        except Exception as e:
            logger.warning(
                "Failed to validate interview_plan for planner: %s. Re-initializing.",
                e,
            )

    from app.ai.coverage_decision import initialize_plan_for_session

    return initialize_plan_for_session(
        role=session.role,
        mode=session.mode,
        target_turns=session.target_turns or 5,
    )


def persist_planner_decision(
    db: DBSession,
    session: InterviewSession,
    decision: PlannerDecision,
) -> None:
    """Persist the planner decision in the existing session state JSON.

    No new migration needed — the decision is stored in the existing
    interview_plan JSON under the 'planner_last_decision' key.
    """
    state_row = db.get(SessionState, session.id)
    if state_row is None:
        return

    existing = dict(state_row.interview_plan or {})
    plan = _get_or_create_plan(session)
    existing.update(plan.model_dump())

    # Store the planner decision within the existing plan JSON
    existing["planner_last_decision"] = {
        "target_dimension": decision.target_dimension,
        "objective": decision.objective,
        "rationale": decision.rationale,
        "origin": decision.origin,
        "desired_depth": decision.desired_depth,
        "decided_at": decision.decided_at,
    }

    state_row.interview_plan = existing
    db.flush()


async def run_planner(
    db: DBSession,
    provider: LLMProvider,
    session: InterviewSession,
    answered_turn: SessionTurn,
    analysis: TurnAnalysis,
    *,
    persist: bool = True,
) -> PlannerDecision:
    """Run the full planner pipeline for a completed turn.

    1. Build input from session context.
    2. Run the planner.
    3. Optionally persist the decision.
    4. Return the PlannerDecision.

    This is the main integration point for the V2 turn pipeline.
    """
    input_data = build_planner_input(
        session, answered_turn, analysis,
    )

    decision = await plan_next_investigation(
        provider,
        input_data,
        session_id=session.id,
    )

    if persist:
        try:
            persist_planner_decision(db, session, decision)
        except Exception as persist_err:
            logger.warning(
                "Failed to persist PlannerDecision for session %s: %s",
                session.id,
                persist_err,
            )

    return decision
