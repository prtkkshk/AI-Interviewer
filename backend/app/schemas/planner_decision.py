"""V2 Planner Decision schema.

Internal typed result representing WHAT the planner decided should be
investigated next. The architectural boundary is:

  Planner = WHAT (this schema)
  Interviewer = HOW (question wording, move type)

This schema MUST NOT encode actual question wording.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ProbingPolicy(BaseModel):
    """Policy for how to probe the target dimension."""

    model_config = ConfigDict(extra="ignore")

    depth: Literal["surface", "standard", "deep"] = "standard"
    max_follow_ups: int = Field(default=1, ge=0, le=3)
    require_evidence: bool = True
    allow_hypothetical: bool = True
    pressure_level: Literal["low", "medium", "high"] = "medium"


class PlannerDecision(BaseModel):
    """Internal planner decision — WHAT to investigate next."""

    model_config = ConfigDict(extra="ignore")

    # Core targeting
    target_dimension: str
    objective: str  # e.g., "Verify candidate can prioritize using RICE under constraint"
    rationale: str

    # Origin tracking
    origin: Literal["planned", "emergent"] = "planned"
    triggered_by_turn: int | None = None
    triggered_by_signal: str | None = None

    # Probing guidance
    desired_depth: Literal["surface", "standard", "deep"] = "standard"
    probing_policy: ProbingPolicy = Field(default_factory=ProbingPolicy)

    # Mode mechanics awareness
    mode_mechanics: dict[str, Any] = Field(default_factory=dict)

    # Budget awareness
    estimated_turns_needed: int = Field(default=1, ge=1, le=3)
    budget_impact: Literal["low", "medium", "high"] = "low"

    # Metadata
    planner_model: str = ""
    planner_prompt_version: int = 1
    decided_at: str = ""


class PlannerDecisionInput(BaseModel):
    """Input to the planner."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    current_turn_index: int
    coverage_state: dict[str, dict]
    interview_plan: dict[str, Any]  # InterviewPlanState
    turn_analysis: dict[str, Any]  # TurnAnalysis
    budget_state: dict[str, Any]
    role: str
    mode: str
    difficulty_vector: dict[str, float] | None = None
