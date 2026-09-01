from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class EvidenceItem(BaseModel):
    quote: str
    turn_id: str | None = None
    verified: bool = False
    match_ratio: float | None = None


class DimensionScore(BaseModel):
    dimension: str
    score: int | None = Field(default=None, ge=1, le=5)
    confidence: Literal["high", "medium", "low"] = "high"
    abstained: bool = False
    rationale: str
    evidence: list[EvidenceItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_score_xor_abstained(self) -> DimensionScore:
        if self.abstained and self.score is not None:
            raise ValueError(f"Dimension '{self.dimension}' abstained but still got a score.")
        if not self.abstained and self.score is None:
            raise ValueError(f"Dimension '{self.dimension}' has no score but did not abstain.")
        return self


class EvaluationReport(BaseModel):
    session_id: str
    dimensions: list[DimensionScore]
    overall_summary: str | None = None
