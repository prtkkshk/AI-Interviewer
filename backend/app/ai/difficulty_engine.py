"""V2 Difficulty Engine — deterministic adaptive difficulty calibration.

Maintains a bounded DifficultyVector and adapts it based on observed
candidate evidence from TurnAnalysis. Provides difficulty guidance to
Planner and DynamicInterviewer without selecting targets or generating
questions.

The engine is stateless at the orchestration level. Oscillation protection
uses InterviewPlanState's existing consecutive_strong/weak counters.

Architectural constraints:
- Does NOT import evaluator modules
- Does NOT import TerminationEngine
- Does NOT import DynamicInterviewer
- Does NOT import Critic
- Does NOT select Planner targets
- Does NOT generate questions
- Does NOT terminate interviews
- Deterministic at the orchestration level (no LLM calls)
- Session-scoped only (no cross-session memory)

Phase 4.1 — Difficulty Engine and Adaptive Difficulty Calibration.
"""

from __future__ import annotations

import logging

from app.schemas.difficulty import DifficultyVector
from app.schemas.turn_analysis import QualityCategory, TurnAnalysis

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Difficulty level boundaries (from existing schema)
# -----------------------------------------------------------------------

LEVEL_BEGINNER = 1
LEVEL_STANDARD = 2
LEVEL_HARD = 3
LEVEL_EXPERT = 4

_LEVEL_LABELS: dict[int, str] = {
    LEVEL_BEGINNER: "Beginner",
    LEVEL_STANDARD: "Standard",
    LEVEL_HARD: "Hard",
    LEVEL_EXPERT: "Expert",
}

# Maximum absolute adjustment per dimension per turn
_MAX_STEP = 0.08

# Minimum consecutive same-direction signals before allowing a level change
_HYSTERESIS_THRESHOLD = 2

# Oscillation guard: minimum turns between level changes
_MIN_TURNS_BETWEEN_CHANGES = 2

# Dimension names in canonical order
DIMENSION_NAMES: list[str] = [
    "conceptual_difficulty",
    "ambiguity",
    "analytical_reasoning",
    "technical_depth",
    "tradeoff_complexity",
    "pressure",
    "communication_demand",
]

# Quality-based adjustment multipliers
_STRONG_ADJUSTMENT: float = 1.0
_ADEQUATE_ADJUSTMENT: float = 0.0
_WEAK_ADJUSTMENT: float = -1.0
_EMPTY_ADJUSTMENT: float = -0.5
_OFF_TOPIC_ADJUSTMENT: float = -0.3
_CONTRADICTION_PENALTY: float = -0.06
_UNCERTAINTY_PENALTY: float = -0.03

# Dimension sensitivity by mode (multiplier applied to adjustment)
_MODE_SENSITIVITY: dict[str, dict[str, float]] = {
    "standard": {
        "conceptual_difficulty": 1.0,
        "ambiguity": 0.8,
        "analytical_reasoning": 1.0,
        "technical_depth": 0.6,
        "tradeoff_complexity": 0.9,
        "pressure": 0.5,
        "communication_demand": 0.7,
    },
    "product_sense": {
        "conceptual_difficulty": 1.0,
        "ambiguity": 1.2,
        "analytical_reasoning": 1.0,
        "technical_depth": 0.5,
        "tradeoff_complexity": 1.2,
        "pressure": 0.8,
        "communication_demand": 0.8,
    },
    "metrics": {
        "conceptual_difficulty": 0.9,
        "ambiguity": 0.7,
        "analytical_reasoning": 1.2,
        "technical_depth": 1.0,
        "tradeoff_complexity": 0.8,
        "pressure": 0.6,
        "communication_demand": 0.7,
    },
    "behavioral": {
        "conceptual_difficulty": 0.7,
        "ambiguity": 0.6,
        "analytical_reasoning": 0.8,
        "technical_depth": 0.4,
        "tradeoff_complexity": 0.7,
        "pressure": 0.9,
        "communication_demand": 1.2,
    },
}


# -----------------------------------------------------------------------
# Difficulty guidance (provided to Planner / DynamicInterviewer)
# -----------------------------------------------------------------------


class DifficultyGuidance:
    """Candidate-safe difficulty guidance for downstream components.

    This is what Planner and DynamicInterviewer receive. It does NOT
    expose raw dimension values.
    """

    __slots__ = (
        "level_label",
        "level_numeric",
        "probing_depth",
        "pressure_hint",
        "complexity_hint",
        "description",
    )

    def __init__(
        self,
        level_label: str,
        level_numeric: int,
        probing_depth: str,
        pressure_hint: str,
        complexity_hint: str,
        description: str,
    ) -> None:
        self.level_numeric = max(LEVEL_BEGINNER, min(LEVEL_EXPERT, level_numeric))
        self.level_label = _LEVEL_LABELS.get(self.level_numeric, "Standard")
        self.probing_depth = probing_depth
        self.pressure_hint = pressure_hint
        self.complexity_hint = complexity_hint
        self.description = description


# -----------------------------------------------------------------------
# Core engine (stateless)
# -----------------------------------------------------------------------


class DifficultyEngine:
    """Deterministic difficulty engine — stateless calibration service.

    Each calibration call takes the current vector, a TurnAnalysis, and
    the plan's oscillation counters, and returns an adjusted
    DifficultyVector. The engine holds no session-level state;
    oscillation protection uses InterviewPlanState counters.
    """

    # ------------------------------------------------------------------
    # Starting difficulty
    # ------------------------------------------------------------------

    @staticmethod
    def calibrate_starting_difficulty(
        level: int,
        mode: str = "standard",
    ) -> DifficultyVector:
        """Create a starting DifficultyVector from a user-facing level.

        Uses the existing DifficultyVector.from_level() to preserve
        established mappings. Mode-specific adjustments are applied
        on top of the base vector.
        """
        level = max(LEVEL_BEGINNER, min(LEVEL_EXPERT, level))
        mode = mode.lower().replace("-", "_").replace(" ", "_")

        vector = DifficultyVector.from_level(level, profile="standard")

        # Apply mode-specific sensitivity adjustments to the base values
        sensitivity = _MODE_SENSITIVITY.get(mode, _MODE_SENSITIVITY["standard"])
        adjusted: dict[str, float] = {}
        for dim_name in DIMENSION_NAMES:
            base_val = getattr(vector, dim_name)
            mode_mult = sensitivity.get(dim_name, 1.0)
            # Shift slightly toward mode emphasis without exceeding bounds
            adjustment = (base_val - 0.5) * (mode_mult - 1.0) * 0.3
            adjusted[dim_name] = max(0.0, min(1.0, base_val + adjustment))

        vector = DifficultyVector(
            conceptual_difficulty=adjusted["conceptual_difficulty"],
            ambiguity=adjusted["ambiguity"],
            analytical_reasoning=adjusted["analytical_reasoning"],
            technical_depth=adjusted["technical_depth"],
            tradeoff_complexity=adjusted["tradeoff_complexity"],
            pressure=adjusted["pressure"],
            communication_demand=adjusted["communication_demand"],
            overall_level=level,
        )
        return vector

    # ------------------------------------------------------------------
    # Adaptive calibration (stateless)
    # ------------------------------------------------------------------

    @staticmethod
    def adapt_difficulty(
        current_vector: DifficultyVector,
        analysis: TurnAnalysis,
        mode: str = "standard",
        consecutive_strong: int = 0,
        consecutive_weak: int = 0,
        turns_since_level_change: int = 5,
    ) -> DifficultyVector:
        """Adjust difficulty based on observed candidate evidence.

        Uses TurnAnalysis signals (quality category, strengths, weaknesses,
        uncertainty, contradictions, coverage classifications, mode-specific
        signals) to make bounded, gradual adjustments.

        Oscillation protection uses the plan's existing counters:
        - consecutive_strong: consecutive turns with strong quality
        - consecutive_weak: consecutive turns with weak quality
        - turns_since_level_change: turns since last difficulty level change

        Returns an updated DifficultyVector with clamped bounds.
        """
        if analysis is None:
            return current_vector

        mode = mode.lower().replace("-", "_").replace(" ", "_")
        sensitivity = _MODE_SENSITIVITY.get(mode, _MODE_SENSITIVITY["standard"])

        # Start with a copy of current dimensions
        dims: dict[str, float] = {}
        for dim_name in DIMENSION_NAMES:
            dims[dim_name] = getattr(current_vector, dim_name)

        # --- Step 1: Base adjustment from overall turn quality ---
        quality = analysis.overall_turn_quality
        base_adj = _quality_to_adjustment(quality)

        # --- Step 2: Apply per-dimension adjustments ---
        for dim_name in DIMENSION_NAMES:
            adj = base_adj * _MAX_STEP

            # Mode sensitivity multiplier
            adj *= sensitivity.get(dim_name, 1.0)

            # --- Step 3: Strength signals boost relevant dimensions ---
            for strength in analysis.strength_signals:
                if strength.dimension_id == dim_name:
                    adj += (
                        _STRONG_ADJUSTMENT * _MAX_STEP * 0.5
                        * sensitivity.get(dim_name, 1.0)
                    )

            # --- Step 4: Weakness signals reduce relevant dimensions ---
            for weakness in analysis.weakness_signals:
                if weakness.dimension_id == dim_name:
                    adj += (
                        _WEAK_ADJUSTMENT * _MAX_STEP * 0.5
                        * sensitivity.get(dim_name, 1.0)
                    )

            # --- Step 5: Uncertainty signals ---
            for uncertainty in analysis.uncertainty_signals:
                if uncertainty.dimension_id == dim_name:
                    adj += _UNCERTAINTY_PENALTY

            # --- Step 6: Contradiction penalty ---
            for contradiction in analysis.contradiction_flags:
                if contradiction.dimension_id == dim_name:
                    adj += _CONTRADICTION_PENALTY

            # --- Step 7: Coverage-based adjustment ---
            for cov_item in analysis.coverage_classifications:
                if cov_item.dimension_id == dim_name:
                    cov_quality = cov_item.assessed_quality.lower()
                    if cov_quality == "strong":
                        adj += _STRONG_ADJUSTMENT * _MAX_STEP * 0.3
                    elif cov_quality == "weak":
                        adj += _WEAK_ADJUSTMENT * _MAX_STEP * 0.3

            # Clamp per-dimension step
            adj = max(-_MAX_STEP, min(_MAX_STEP, adj))

            # Apply and clamp to [0.0, 1.0]
            dims[dim_name] = max(0.0, min(1.0, dims[dim_name] + adj))

        # --- Step 8: Compute aggregate level ---
        new_level = _compute_level(dims)

        # --- Step 9: Hysteresis / oscillation protection ---
        new_level = _apply_hysteresis(
            new_level,
            current_level=current_vector.overall_level,
            consecutive_strong=consecutive_strong,
            consecutive_weak=consecutive_weak,
            turns_since_level_change=turns_since_level_change,
        )

        # --- Step 10: Build output vector ---
        result = DifficultyVector(
            conceptual_difficulty=dims["conceptual_difficulty"],
            ambiguity=dims["ambiguity"],
            analytical_reasoning=dims["analytical_reasoning"],
            technical_depth=dims["technical_depth"],
            tradeoff_complexity=dims["tradeoff_complexity"],
            pressure=dims["pressure"],
            communication_demand=dims["communication_demand"],
            overall_level=new_level,
        )

        return result

    # ------------------------------------------------------------------
    # Guidance generation
    # ------------------------------------------------------------------

    @staticmethod
    def get_difficulty_guidance(vector: DifficultyVector) -> DifficultyGuidance:
        """Generate candidate-safe difficulty guidance from a vector.

        Does NOT expose raw dimension values. Only provides
        level label, probing depth, pressure hint, and description.
        """
        level = vector.overall_level

        if level <= LEVEL_BEGINNER:
            return DifficultyGuidance(
                level_label="Beginner",
                level_numeric=level,
                probing_depth="surface",
                pressure_hint="low",
                complexity_hint="scaffolded",
                description="Foundational concepts with guided structure.",
            )
        elif level == LEVEL_STANDARD:
            return DifficultyGuidance(
                level_label="Standard",
                level_numeric=level,
                probing_depth="standard",
                pressure_hint="medium",
                complexity_hint="standard",
                description="Practical application with moderate challenge.",
            )
        elif level == LEVEL_HARD:
            return DifficultyGuidance(
                level_label="Hard",
                level_numeric=level,
                probing_depth="deep",
                pressure_hint="high",
                complexity_hint="challenging",
                description="Complex scenarios requiring structured tradeoff analysis.",
            )
        else:  # EXPERT
            return DifficultyGuidance(
                level_label="Expert",
                level_numeric=level,
                probing_depth="deep",
                pressure_hint="high",
                complexity_hint="challenging",
                description="Expert-level challenges with deep probing and strong pressure.",
            )

    # ------------------------------------------------------------------
    # Safe fallback
    # ------------------------------------------------------------------

    @staticmethod
    def safe_fallback(
        current_vector: DifficultyVector | None,
        starting_level: int = LEVEL_STANDARD,
    ) -> DifficultyVector:
        """Produce a safe fallback vector when calibration fails.

        Preserves the previous vector if available, otherwise falls back
        to the starting level. Never terminates the interview.
        """
        if current_vector is not None:
            logger.warning(
                "Difficulty calibration failed; preserving previous vector "
                "(level=%d)",
                current_vector.overall_level,
            )
            return current_vector

        logger.warning(
            "Difficulty calibration failed; falling back to starting level %d",
            starting_level,
        )
        return DifficultyEngine.calibrate_starting_difficulty(starting_level)


# -----------------------------------------------------------------------
# Module-level helpers (not methods — keeps engine stateless)
# -----------------------------------------------------------------------


def _quality_to_adjustment(quality: str) -> float:
    """Map a TurnAnalysis quality category to a difficulty adjustment."""
    q = quality.lower().strip()
    if q == QualityCategory.STRONG:
        return _STRONG_ADJUSTMENT
    elif q == QualityCategory.ADEQUATE:
        return _ADEQUATE_ADJUSTMENT
    elif q == QualityCategory.WEAK:
        return _WEAK_ADJUSTMENT
    elif q == QualityCategory.EMPTY:
        return _EMPTY_ADJUSTMENT
    elif q == QualityCategory.OFF_TOPIC:
        return _OFF_TOPIC_ADJUSTMENT
    elif q == QualityCategory.CONTRADICTORY:
        return _WEAK_ADJUSTMENT
    elif q == QualityCategory.INSUFFICIENT:
        return _EMPTY_ADJUSTMENT
    else:
        return _ADEQUATE_ADJUSTMENT


def _compute_level(dims: dict[str, float]) -> int:
    """Compute aggregate difficulty level from dimension values.

    Uses the mean of all dimensions to map to a level.
    """
    values = [dims[d] for d in DIMENSION_NAMES]
    mean = sum(values) / len(values) if values else 0.4

    if mean < 0.3:
        return LEVEL_BEGINNER
    elif mean < 0.55:
        return LEVEL_STANDARD
    elif mean < 0.8:
        return LEVEL_HARD
    else:
        return LEVEL_EXPERT


def _apply_hysteresis(
    proposed_level: int,
    *,
    current_level: int,
    consecutive_strong: int,
    consecutive_weak: int,
    turns_since_level_change: int,
) -> int:
    """Apply hysteresis to prevent oscillation.

    Uses InterviewPlanState's existing counters:
    - consecutive_strong: consecutive turns with strong quality
    - consecutive_weak: consecutive turns with weak quality
    - turns_since_level_change: turns since last difficulty level change

    Rules:
    1. Require _HYSTERESIS_THRESHOLD consecutive same-direction signals
       before allowing a level change.
    2. Enforce _MIN_TURNS_BETWEEN_CHANGES gap between changes.
    """
    # No change needed
    if proposed_level == current_level:
        return current_level

    # Check minimum turns between changes
    if turns_since_level_change < _MIN_TURNS_BETWEEN_CHANGES:
        return current_level

    # Check consecutive signal threshold
    if proposed_level > current_level:
        # Increasing difficulty requires consecutive strong signals
        if consecutive_strong < _HYSTERESIS_THRESHOLD:
            return current_level
    else:
        # Decreasing difficulty requires consecutive weak signals
        if consecutive_weak < _HYSTERESIS_THRESHOLD:
            return current_level

    # Change allowed
    logger.info(
        "Difficulty level changed: %d -> %d (consecutive_strong=%d, "
        "consecutive_weak=%d, turns_since_change=%d)",
        current_level,
        proposed_level,
        consecutive_strong,
        consecutive_weak,
        turns_since_level_change,
    )
    return proposed_level
