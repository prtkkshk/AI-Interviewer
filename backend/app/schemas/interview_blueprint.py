"""V2 Interview Blueprint schema.

The blueprint is a planning prior generated from the approved resume/JD/profile.
It is NOT a script — it guides the planner and interviewer but does not determine
exact question wording.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CompetencyPriority(BaseModel):
    """Priority weighting for a competency in this interview."""

    model_config = ConfigDict(extra="ignore")

    dimension_id: str
    priority: float = Field(default=1.0, ge=0.0, le=10.0)
    reason: str = ""


class CandidateGap(BaseModel):
    """Identified gap in candidate profile relative to role requirements."""

    model_config = ConfigDict(extra="ignore")

    dimension_id: str
    gap_description: str
    severity: float = Field(default=1.0, ge=0.0, le=1.0)


class JDRequirement(BaseModel):
    """A single requirement extracted from the job description."""

    model_config = ConfigDict(extra="ignore")

    requirement_id: str
    text: str
    competency_tags: list[str] = Field(default_factory=list)
    is_must_have: bool = True


class InterviewBlueprint(BaseModel):
    """Session-specific interview blueprint generated from approved profile + JD."""

    model_config = ConfigDict(extra="ignore")

    # Identity & ownership
    session_id: str
    user_id: str
    role: str
    mode: str

    # Source references
    profile_revision_id: str | None = None
    profile_version: int = 1
    jd_version: int = 1

    # Role requirements
    jd_requirements: list[JDRequirement] = Field(default_factory=list)
    must_have_competencies: list[str] = Field(default_factory=list)
    nice_to_have_competencies: list[str] = Field(default_factory=list)

    # Candidate analysis
    candidate_evidence: dict[str, list[str]] = Field(default_factory=dict)
    candidate_gaps: list[CandidateGap] = Field(default_factory=list)
    competency_priorities: list[CompetencyPriority] = Field(default_factory=list)

    # Difficulty & depth
    difficulty_floor: int = Field(default=1, ge=1, le=4)
    recommended_depth: str = "medium"  # short | medium | complete | expert
    estimated_duration_minutes: int = 30

    # Mode-specific guidance
    mode_specific_notes: dict[str, Any] = Field(default_factory=dict)

    # Metadata
    source_model: str = ""
    source_prompt_version: int = 1
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    is_fallback: bool = False
    fallback_reason: str | None = None


class BlueprintGenerationInput(BaseModel):
    """Input required to generate a blueprint."""

    model_config = ConfigDict(extra="ignore")

    role: str
    mode: str
    structured_profile: dict[str, Any]
    jd_text: str | None = None
    target_turns: int = 6


class BlueprintGenerationOutput(BaseModel):
    """Output from blueprint generation."""

    model_config = ConfigDict(extra="ignore")

    blueprint: InterviewBlueprint
    generation_metadata: dict[str, Any] = Field(default_factory=dict)
