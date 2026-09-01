"""Graph state for the LangGraph interview-turn pipeline (migration plan s5).

``TurnGraphState`` is deliberately a ``TypedDict`` — not a Pydantic model —
because it carries live SQLAlchemy ORM objects and per-request runtime
callbacks that must never be validated or serialized. There is no LangGraph
checkpointer in this migration; the application database remains the single
source of truth, so non-serializable values in state are safe. If a
checkpointer is ever added later, all ORM objects and callbacks must move out
of state first.

Public/internal partition:

* **Public candidate state** — the only data that may ever reach the candidate:
  ``answer_text``, ``client_turn_id``, ``turn_index``, ``next_question``,
  ``next_turn_type``, and the final ``output`` (``V2TurnOutput`` is the sole
  public contract and already forbids extra fields).
* **Everything else is internal** — runtime handles, loaded entities, and
  pipeline artifacts. Hidden state (``hidden_root_cause``, ``scenario_state``,
  ``pushback_state``, ``follow_up_queue``, guardrail counters), raw secrets,
  and authentication tokens are **never** part of graph state; they stay in
  their ``SessionState`` ORM rows and are accessed only by the nodes that need
  them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypedDict

from sqlalchemy.orm import Session as DBSession

from app.ai.provider import LLMProvider
from app.models.session import InterviewSession, SessionTurn
from app.schemas.corpus import CorpusQueryResult
from app.schemas.critic import CriticResult
from app.schemas.internal_events import InternalEvent
from app.schemas.interview_budget import InterviewBudget
from app.schemas.interview_plan import InterviewPlanState
from app.schemas.planner_decision import PlannerDecision
from app.schemas.termination import TerminationDecision
from app.schemas.turn_analysis import TurnAnalysis
from app.schemas.turn_controller import V2TurnOutput


class TurnGraphState(TypedDict, total=False):
    """Per-turn state for the interview StateGraph.

    Execution is strictly sequential, so no reducers are needed — LangGraph's
    default last-write-wins merge is correct.
    """

    # --- request context (public candidate data) ---
    user_id: str
    session_id: str
    answer_text: str  # untrusted candidate input
    client_turn_id: str | None
    modality: str

    # --- per-request runtime handles (internal; never serialized, never traced) ---
    db: DBSession
    provider: LLMProvider
    event_callback: Callable[[InternalEvent], None] | None

    # --- loaded entities (internal) ---
    session: InterviewSession  # live ORM object; single source of truth
    turn: SessionTurn | None  # None only during bootstrap
    is_bootstrap: bool
    turn_index: int
    answered_count: int
    max_turns: int

    # --- pipeline artifacts (internal) ---
    analysis: TurnAnalysis | None
    planner_decision: PlannerDecision | None
    budget: InterviewBudget
    user_requested_end: bool
    termination_decision: TerminationDecision
    is_finished: bool
    termination_reason: str | None
    termination_warning: str | None

    # --- generation loop (internal) ---
    plan: InterviewPlanState
    retrieved_chunks: list[CorpusQueryResult]
    asked_questions: list[str]
    attempt: int  # 1..3
    regeneration_context: str
    proposed_question: str
    proposed_move: str
    critic_result: CriticResult
    next_question: str | None
    next_turn_type: str

    # --- generation routing (internal) ---
    next_turn_index: int
    generation_failed: bool
    validation_status: str  # pass | regenerate | fallback
    gen_start_time: float
    started_at: float
    bootstrap_returned_existing: bool

    # --- output (public contract) ---
    output: V2TurnOutput
