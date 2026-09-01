"""V2 Turn Analysis schema.

Typed representation of one turn's internal analysis.
This is the output of the TurnAnalyzer — it feeds the planner but does NOT
reach the evaluator (which only sees PublicTranscript).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import Mode
from app.schemas.interview_plan import CoverageStatus


class QualityCategory(StrEnum):
    """Quality categories for answer assessment."""

    STRONG = "strong"
    ADEQUATE = "adequate"
    WEAK = "weak"
    OFF_TOPIC = "off_topic"
    EMPTY = "empty"
    INSUFFICIENT = "insufficient"
    CONTRADICTORY = "contradictory"


class StrengthSignal(BaseModel):
    """A positive signal detected in the answer."""

    model_config = ConfigDict(extra="ignore")

    signal_type: str
    dimension_id: str | None = None
    evidence_snippet: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class WeaknessSignal(BaseModel):
    """A weakness or gap detected in the answer."""

    model_config = ConfigDict(extra="ignore")

    signal_type: str
    dimension_id: str | None = None
    evidence_snippet: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class UncertaintySignal(BaseModel):
    """An area where the analyzer is uncertain."""

    model_config = ConfigDict(extra="ignore")

    dimension_id: str
    reason: str
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ContradictionFlag(BaseModel):
    """A contradiction detected within the answer or against prior answers."""

    model_config = ConfigDict(extra="ignore")

    claim: str
    contradicted_by: str
    dimension_id: str | None = None
    severity: str = "info"  # info | warning | critical


class EmergentTarget(BaseModel):
    """A competency that emerged as relevant during this turn but wasn't targeted."""

    model_config = ConfigDict(extra="ignore")

    dimension_id: str
    reason: str
    suggested_priority: float = Field(default=1.0, ge=0.0, le=10.0)


class CoverageClassificationItem(BaseModel):
    """Coverage classification for a single dimension."""

    model_config = ConfigDict(extra="ignore")

    dimension_id: str
    assessed_quality: str  # weak | adequate | strong | unprobed
    evidence_snippet: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    reasoning: str = ""


class TurnAnalysis(BaseModel):
    """Complete analysis of one candidate answer turn."""

    model_config = ConfigDict(extra="ignore")

    # Session context
    session_id: str
    turn_index: int

    # Coverage classification
    coverage_classifications: list[CoverageClassificationItem] = Field(default_factory=list)
    overall_turn_quality: str = QualityCategory.ADEQUATE

    # Signal extraction
    strength_signals: list[StrengthSignal] = Field(default_factory=list)
    weakness_signals: list[WeaknessSignal] = Field(default_factory=list)
    uncertainty_signals: list[UncertaintySignal] = Field(default_factory=list)
    contradiction_flags: list[ContradictionFlag] = Field(default_factory=list)
    emergent_targets: list[EmergentTarget] = Field(default_factory=list)

    # Mode-specific signals
    mode_specific_signals: dict[str, Any] = Field(default_factory=dict)

    # Difficulty snapshot at this turn
    difficulty_snapshot: dict[str, float] = Field(default_factory=dict)

    # Metadata
    analyzer_model: str = ""
    analyzer_prompt_version: int = 1
    latency_ms: int = 0
    analyzed_at: str = ""

    def get_coverage_status(self, dimension_id: str) -> CoverageStatus:
        """Get the assessed coverage status for a dimension."""
        for item in self.coverage_classifications:
            if item.dimension_id == dimension_id:
                if item.assessed_quality == "strong":
                    return CoverageStatus.PROBED_STRONG
                elif item.assessed_quality == "adequate":
                    return CoverageStatus.PROBED_ADEQUATE
                elif item.assessed_quality == "weak":
                    return CoverageStatus.PROBED_WEAK
        return CoverageStatus.UNPROBED

    def has_strong_evidence(self, dimension_id: str) -> bool:
        """Check if this turn provides strong evidence for a dimension."""
        for item in self.coverage_classifications:
            if item.dimension_id == dimension_id and item.assessed_quality == "strong":
                return True
        return False


class TurnAnalysisInput(BaseModel):
    """Input for turn analysis."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    turn_index: int
    question_text: str
    answer_text: str
    current_coverage: dict[str, dict]
    role: str
    mode: Mode
    prior_turns: list[dict] = Field(default_factory=list)
    candidate_profile: dict[str, Any] | None = None
