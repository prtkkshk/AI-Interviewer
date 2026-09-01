"""Schemas for Critic/Validator pass and Dynamic Interviewer Generation."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class CriticResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    on_topic: bool = True
    repeats_prior_question: bool = False
    leaks_hidden_scenario_info: bool = False
    appropriate_difficulty: bool = True
    demeaning_or_unfair: bool = False
    planner_alignment: bool = True
    probing_policy_alignment: bool = True
    objection: str = ""
    verdict: str = "pass"  # pass | regenerate


class DynamicGenerationOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    question_text: str
    move: str = "follow_up"  # probe_assumption | inject_constraint | challenge_tradeoff | force_prioritization | new_topic | follow_up | deescalate | close
    targets_dimension: str = "general"
    rationale: str = ""


class CriticEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session_id: str | None = None
    turn_index: int = 0
    attempt: int = 1
    verdict: str  # pass | regenerate | fallback
    objection: str = ""
    proposed_question: str = ""
    move: str = ""
    targets_dimension: str = ""
