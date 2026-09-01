"""V2 Interview Budget schema.

Typed structures for interview time/turn budgeting.
Locked values per design-v2.md §3.2.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

DEPTH_LITERAL = Literal["short", "medium", "complete", "expert"]


class DepthConfig(BaseModel):
    """Configuration for a specific interview depth."""

    model_config = ConfigDict(extra="ignore")

    name: str
    target_minutes: int
    hard_max_minutes: int
    safety_max_turns: int = 12


# Locked depth configurations (design-v2.md §3.2)
DEPTH_CONFIGS: dict[str, DepthConfig] = {
    "short": DepthConfig(
        name="short",
        target_minutes=20,
        hard_max_minutes=25,
        safety_max_turns=12,
    ),
    "medium": DepthConfig(
        name="medium",
        target_minutes=30,
        hard_max_minutes=40,
        safety_max_turns=12,
    ),
    "complete": DepthConfig(
        name="complete",
        target_minutes=60,
        hard_max_minutes=65,
        safety_max_turns=12,
    ),
    "expert": DepthConfig(
        name="expert",
        target_minutes=60,
        hard_max_minutes=65,
        safety_max_turns=12,
    ),
}


class InterviewBudget(BaseModel):
    """Runtime budget tracking for an interview session."""

    model_config = ConfigDict(extra="ignore")

    # Selected configuration
    depth: DEPTH_LITERAL = "medium"
    target_minutes: int = 30
    hard_max_minutes: int = 40
    safety_max_turns: int = 12

    # Runtime state
    elapsed_minutes: float = 0.0
    elapsed_turns: int = 0
    paused_minutes: float = 0.0
    is_paused: bool = False

    # Derived
    @property
    def remaining_minutes(self) -> float:
        return max(0.0, self.hard_max_minutes - self.elapsed_minutes - self.paused_minutes)

    @property
    def remaining_turns(self) -> int:
        return max(0, self.safety_max_turns - self.elapsed_turns)

    @property
    def progress_ratio(self) -> float:
        if self.target_minutes <= 0:
            return 1.0
        return min(1.0, (self.elapsed_minutes + self.paused_minutes) / self.target_minutes)

    @property
    def is_over_target(self) -> bool:
        return (self.elapsed_minutes + self.paused_minutes) >= self.target_minutes

    @property
    def is_over_hard_max(self) -> bool:
        return (self.elapsed_minutes + self.paused_minutes) >= self.hard_max_minutes

    @property
    def is_turn_budget_exhausted(self) -> bool:
        return self.elapsed_turns >= self.safety_max_turns


class BudgetUpdate(BaseModel):
    """Incremental budget update."""

    model_config = ConfigDict(extra="ignore")

    turn_duration_seconds: float = 0.0
    pause_duration_seconds: float = 0.0
    resume_duration_seconds: float = 0.0


class BudgetStatus(BaseModel):
    """User-facing budget status (excludes internal pressure mechanics)."""

    model_config = ConfigDict(extra="ignore")

    depth: str
    target_minutes: int
    hard_max_minutes: int
    elapsed_minutes: float
    remaining_minutes: float
    progress_percent: int
    turns_used: int
    turns_remaining: int

    @classmethod
    def from_budget(cls, budget: InterviewBudget) -> BudgetStatus:
        return cls(
            depth=budget.depth,
            target_minutes=budget.target_minutes,
            hard_max_minutes=budget.hard_max_minutes,
            elapsed_minutes=budget.elapsed_minutes + budget.paused_minutes,
            remaining_minutes=budget.remaining_minutes,
            progress_percent=int(budget.progress_ratio * 100),
            turns_used=budget.elapsed_turns,
            turns_remaining=budget.remaining_turns,
        )


def get_depth_config(depth: DEPTH_LITERAL) -> DepthConfig:
    """Get the locked configuration for a depth."""
    return DEPTH_CONFIGS.get(depth, DEPTH_CONFIGS["medium"])


def create_budget(depth: DEPTH_LITERAL = "medium") -> InterviewBudget:
    """Create a new budget with locked depth configuration."""
    config = get_depth_config(depth)
    return InterviewBudget(
        depth=depth,
        target_minutes=config.target_minutes,
        hard_max_minutes=config.hard_max_minutes,
        safety_max_turns=config.safety_max_turns,
    )


def initialize_budget_state(depth: DEPTH_LITERAL = "medium") -> dict:
    """Build the initial budget_state dict for session_state.interview_plan.

    This is the runtime-safe subset of InterviewBudget that gets persisted in the
    plan JSON. It deliberately excludes ``safety_max_turns`` — the safety-turn
    budget is an internal pressure lever that lives on the session object and must
    not be exposed through the plan JSON or to the planner.

    Returns a plain dict suitable for JSON serialization.
    """
    budget = create_budget(depth)
    data = budget.model_dump()
    # Remove internal pressure field — kept on InterviewSession.safety_max_turns
    data.pop("safety_max_turns", None)
    return data
