"""V2 Difficulty Vector schema.

Internal difficulty representation. User-facing levels remain:
- Beginner (1)
- Standard (2)
- Hard (3)
- Expert (4)

The internal vector supports finer-grained dimensions for planner/analyzer use.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DifficultyVector(BaseModel):
    """Internal difficulty vector with bounded dimensions."""

    model_config = ConfigDict(extra="ignore")

    # Core dimensions (0.0 to 1.0 each)
    conceptual_difficulty: float = Field(default=0.3, ge=0.0, le=1.0)
    ambiguity: float = Field(default=0.3, ge=0.0, le=1.0)
    analytical_reasoning: float = Field(default=0.3, ge=0.0, le=1.0)
    technical_depth: float = Field(default=0.3, ge=0.0, le=1.0)
    tradeoff_complexity: float = Field(default=0.3, ge=0.0, le=1.0)
    pressure: float = Field(default=0.3, ge=0.0, le=1.0)
    communication_demand: float = Field(default=0.3, ge=0.0, le=1.0)

    # Computed aggregate
    overall_level: int = Field(default=2, ge=1, le=4)  # 1=Beginner, 2=Standard, 3=Hard, 4=Expert

    # Metadata
    calibrated_at: str = ""
    calibration_model: str = ""
    calibration_prompt_version: int = 1

    # Human-readable label
    @property
    def level_label(self) -> str:
        labels = {1: "Beginner", 2: "Standard", 3: "Hard", 4: "Expert"}
        return labels.get(self.overall_level, "Standard")

    def to_dict(self) -> dict[str, float]:
        """Export as dict for logging/persistence."""
        return {
            "conceptual_difficulty": self.conceptual_difficulty,
            "ambiguity": self.ambiguity,
            "analytical_reasoning": self.analytical_reasoning,
            "technical_depth": self.technical_depth,
            "tradeoff_complexity": self.tradeoff_complexity,
            "pressure": self.pressure,
            "communication_demand": self.communication_demand,
            "overall_level": float(self.overall_level),
        }

    @classmethod
    def from_level(cls, level: int, profile: str = "standard") -> DifficultyVector:
        """Create a difficulty vector from a user-facing level."""
        base_values = {
            1: 0.2,  # Beginner
            2: 0.4,  # Standard
            3: 0.7,  # Hard
            4: 0.9,  # Expert
        }
        base = base_values.get(level, 0.4)

        # Profile adjustments
        if profile == "analytical":
            return cls(
                conceptual_difficulty=base + 0.1,
                ambiguity=base - 0.1,
                analytical_reasoning=base + 0.2,
                technical_depth=base,
                tradeoff_complexity=base + 0.1,
                pressure=base - 0.1,
                communication_demand=base,
                overall_level=level,
            )
        elif profile == "technical":
            return cls(
                conceptual_difficulty=base,
                ambiguity=base,
                analytical_reasoning=base + 0.1,
                technical_depth=base + 0.2,
                tradeoff_complexity=base + 0.1,
                pressure=base,
                communication_demand=base - 0.1,
                overall_level=level,
            )
        else:  # standard
            return cls(
                conceptual_difficulty=base,
                ambiguity=base,
                analytical_reasoning=base,
                technical_depth=base,
                tradeoff_complexity=base,
                pressure=base,
                communication_demand=base,
                overall_level=level,
            )


class DifficultyCalibrationInput(BaseModel):
    """Input for difficulty calibration."""

    model_config = ConfigDict(extra="ignore")

    role: str
    mode: str
    candidate_profile: dict[str, Any] | None = None
    jd_requirements: list[dict] = Field(default_factory=list)
    session_depth: str = "medium"


class DifficultyCalibrationOutput(BaseModel):
    """Output from difficulty calibration."""

    model_config = ConfigDict(extra="ignore")

    vector: DifficultyVector
    recommended_starting_level: int = Field(default=2, ge=1, le=4)
    rationale: str = ""
