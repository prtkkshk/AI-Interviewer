"""Schemas for InterviewPlanState, coverage tracking, and classifier responses."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class CoverageStatus(str, Enum):
    UNPROBED = "unprobed"
    PROBED_WEAK = "probed_weak"
    PROBED_ADEQUATE = "probed_adequate"
    PROBED_STRONG = "probed_strong"


class ObjectivePhase(str, Enum):
    """High-level interview objective phases.

    Progression: baseline -> breadth -> deep_probe -> weakness_re_probe -> stress_test -> close
    """
    BASELINE = "baseline"
    BREADTH = "breadth"
    DEEP_PROBE = "deep_probe"
    WEAKNESS_RE_PROBE = "weakness_re_probe"
    STRESS_TEST = "stress_test"
    CLOSE = "close"


class DimensionCoverage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: CoverageStatus = CoverageStatus.UNPROBED
    turns: list[int] = Field(default_factory=list)
    last_evidence_snippet: str | None = None
    last_assessment_note: str | None = None


class QuestionFingerprint(BaseModel):
    model_config = ConfigDict(extra="ignore")

    turn_index: int
    question_text: str
    embedding: list[float] | None = None


class InterviewPlanState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    coverage: dict[str, DimensionCoverage] = Field(default_factory=dict)
    asked_fingerprints: list[QuestionFingerprint] = Field(default_factory=list)
    difficulty_level: int = 1
    turns_remaining_target: int = 5
    rolling_summary: str = ""
    consecutive_strong_turns: int = 0
    consecutive_weak_turns: int = 0
    total_turns_covered: int = 0
    objective_phase: ObjectivePhase = ObjectivePhase.BASELINE


class CoverageClassificationItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    dimension_id: str
    assessed_quality: str = "adequate"  # weak | adequate | strong | unprobed
    evidence_snippet: str = ""
    confidence: float = 1.0
    reasoning: str = ""


class CoverageClassificationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    targeted_dimensions: list[CoverageClassificationItem] = Field(default_factory=list)
    turn_quality: str = "adequate"  # weak | adequate | strong
    summary_of_answer: str = ""
