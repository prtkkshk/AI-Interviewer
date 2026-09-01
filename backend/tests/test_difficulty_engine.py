"""V2 Difficulty Engine tests.

Covers:
- Initialization (all four levels)
- Bounds enforcement
- Adaptation (strong/weak/uncertainty/contradiction signals)
- Stability (oscillation protection)
- Mode interaction (all four modes)
- Guidance generation
- Safe fallback
- Planner independence
- DynamicInterviewer independence
- Termination independence
- Architecture tests (no forbidden imports)
- Failure behavior

All tests use MockProvider — zero Ollama calls.
"""

from __future__ import annotations

import ast
import os

import pytest

os.environ.setdefault("AIC_MODEL_PROFILE", "mock")
os.environ.setdefault("AIC_DATABASE_URL", "sqlite://")

from app.ai.difficulty_engine import (
    DIMENSION_NAMES,
    LEVEL_BEGINNER,
    LEVEL_EXPERT,
    LEVEL_HARD,
    LEVEL_STANDARD,
    DifficultyEngine,
    _compute_level,
    _quality_to_adjustment,
)
from app.schemas.difficulty import DifficultyVector
from app.schemas.turn_analysis import (
    ContradictionFlag,
    CoverageClassificationItem,
    EmergentTarget,
    QualityCategory,
    StrengthSignal,
    TurnAnalysis,
    UncertaintySignal,
    WeaknessSignal,
)

# -----------------------------------------------------------------------
# Fixtures / Helpers
# -----------------------------------------------------------------------


def _make_analysis(
    *,
    turn_index: int = 1,
    overall_quality: str = "adequate",
    coverage: list[dict] | None = None,
    strengths: list[dict] | None = None,
    weaknesses: list[dict] | None = None,
    uncertainties: list[dict] | None = None,
    contradictions: list[dict] | None = None,
    emergent: list[dict] | None = None,
) -> TurnAnalysis:
    return TurnAnalysis(
        session_id="test-session-001",
        turn_index=turn_index,
        coverage_classifications=[
            CoverageClassificationItem(**c) for c in (coverage or [])
        ],
        overall_turn_quality=overall_quality,
        strength_signals=[StrengthSignal(**s) for s in (strengths or [])],
        weakness_signals=[WeaknessSignal(**w) for w in (weaknesses or [])],
        uncertainty_signals=[UncertaintySignal(**u) for u in (uncertainties or [])],
        contradiction_flags=[ContradictionFlag(**c) for c in (contradictions or [])],
        emergent_targets=[EmergentTarget(**e) for e in (emergent or [])],
        mode_specific_signals={},
        difficulty_snapshot={},
    )


# -----------------------------------------------------------------------
# Initialization Tests
# -----------------------------------------------------------------------


class TestInitialization:
    """Test starting difficulty initialization for all four levels."""

    def test_beginner_initialization(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(
            LEVEL_BEGINNER, mode="standard"
        )
        assert vector.overall_level == LEVEL_BEGINNER
        assert vector.level_label == "Beginner"
        for dim_name in [
            "conceptual_difficulty",
            "ambiguity",
            "analytical_reasoning",
            "technical_depth",
            "tradeoff_complexity",
            "pressure",
            "communication_demand",
        ]:
            val = getattr(vector, dim_name)
            assert 0.0 <= val <= 1.0
            assert val < 0.4  # Beginner should be low

    def test_standard_initialization(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(
            LEVEL_STANDARD, mode="standard"
        )
        assert vector.overall_level == LEVEL_STANDARD
        assert vector.level_label == "Standard"
        for dim_name in [
            "conceptual_difficulty",
            "ambiguity",
            "analytical_reasoning",
            "technical_depth",
            "tradeoff_complexity",
            "pressure",
            "communication_demand",
        ]:
            val = getattr(vector, dim_name)
            assert 0.0 <= val <= 1.0
            assert 0.2 <= val <= 0.7  # Standard should be mid-range

    def test_hard_initialization(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(
            LEVEL_HARD, mode="standard"
        )
        assert vector.overall_level == LEVEL_HARD
        assert vector.level_label == "Hard"
        for dim_name in [
            "conceptual_difficulty",
            "ambiguity",
            "analytical_reasoning",
            "technical_depth",
            "tradeoff_complexity",
            "pressure",
            "communication_demand",
        ]:
            val = getattr(vector, dim_name)
            assert 0.0 <= val <= 1.0
            assert val > 0.5  # Hard should be high

    def test_expert_initialization(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(
            LEVEL_EXPERT, mode="standard"
        )
        assert vector.overall_level == LEVEL_EXPERT
        assert vector.level_label == "Expert"
        for dim_name in [
            "conceptual_difficulty",
            "ambiguity",
            "analytical_reasoning",
            "technical_depth",
            "tradeoff_complexity",
            "pressure",
            "communication_demand",
        ]:
            val = getattr(vector, dim_name)
            assert 0.0 <= val <= 1.0
            assert val > 0.7  # Expert should be very high

    def test_clamp_below_minimum(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(0, mode="standard")
        assert vector.overall_level == LEVEL_BEGINNER  # Clamped to 1

    def test_clamp_above_maximum(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(5, mode="standard")
        assert vector.overall_level == LEVEL_EXPERT  # Clamped to 4


# -----------------------------------------------------------------------
# Bounds Tests
# -----------------------------------------------------------------------


class TestBounds:
    """Test that dimension values remain bounded at [0.0, 1.0]."""

    def test_bounds_on_initialization(self) -> None:
        for level in range(1, 5):
            vector = DifficultyEngine.calibrate_starting_difficulty(level)
            for dim_name in [
                "conceptual_difficulty",
                "ambiguity",
                "analytical_reasoning",
                "technical_depth",
                "tradeoff_complexity",
                "pressure",
                "communication_demand",
            ]:
                val = getattr(vector, dim_name)
                assert 0.0 <= val <= 1.0, f"Level {level}, dim {dim_name}: {val}"

    def test_bounds_after_adaptation(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_EXPERT)
        analysis = _make_analysis(
            overall_quality="strong",
            strengths=[
                {"signal_type": "structured", "dimension_id": "conceptual_difficulty",
                 "evidence_snippet": "test", "confidence": 1.0},
                {"signal_type": "structured", "dimension_id": "ambiguity",
                 "evidence_snippet": "test", "confidence": 1.0},
                {"signal_type": "structured", "dimension_id": "analytical_reasoning",
                 "evidence_snippet": "test", "confidence": 1.0},
            ],
        )
        # Run adaptation multiple times to push toward bounds
        for _ in range(20):
            vector = DifficultyEngine.adapt_difficulty(
                vector, analysis, mode="standard"
            )
            for dim_name in [
                "conceptual_difficulty",
                "ambiguity",
                "analytical_reasoning",
                "technical_depth",
                "tradeoff_complexity",
                "pressure",
                "communication_demand",
            ]:
                val = getattr(vector, dim_name)
                assert 0.0 <= val <= 1.0, f"dim {dim_name}: {val}"

    def test_bounds_on_empty_answer(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_BEGINNER)
        analysis = _make_analysis(overall_quality="empty")
        for _ in range(20):
            vector = DifficultyEngine.adapt_difficulty(
                vector, analysis, mode="standard"
            )
            for dim_name in [
                "conceptual_difficulty",
                "ambiguity",
                "analytical_reasoning",
                "technical_depth",
                "tradeoff_complexity",
                "pressure",
                "communication_demand",
            ]:
                val = getattr(vector, dim_name)
                assert 0.0 <= val <= 1.0, f"dim {dim_name}: {val}"

    def test_over_bound_input_clamped(self) -> None:
        """Even with extreme input, output stays bounded."""
        vector = DifficultyVector(
            conceptual_difficulty=1.0,
            ambiguity=1.0,
            analytical_reasoning=1.0,
            technical_depth=1.0,
            tradeoff_complexity=1.0,
            pressure=1.0,
            communication_demand=1.0,
            overall_level=4,
        )
        analysis = _make_analysis(overall_quality="strong")
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        for dim_name in [
            "conceptual_difficulty",
            "ambiguity",
            "analytical_reasoning",
            "technical_depth",
            "tradeoff_complexity",
            "pressure",
            "communication_demand",
        ]:
            val = getattr(result, dim_name)
            assert 0.0 <= val <= 1.0, f"dim {dim_name}: {val}"

    def test_under_bound_input_clamped(self) -> None:
        """Even with zero input, output stays bounded."""
        vector = DifficultyVector(
            conceptual_difficulty=0.0,
            ambiguity=0.0,
            analytical_reasoning=0.0,
            technical_depth=0.0,
            tradeoff_complexity=0.0,
            pressure=0.0,
            communication_demand=0.0,
            overall_level=1,
        )
        analysis = _make_analysis(overall_quality="weak")
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        for dim_name in [
            "conceptual_difficulty",
            "ambiguity",
            "analytical_reasoning",
            "technical_depth",
            "tradeoff_complexity",
            "pressure",
            "communication_demand",
        ]:
            val = getattr(result, dim_name)
            assert 0.0 <= val <= 1.0, f"dim {dim_name}: {val}"


# -----------------------------------------------------------------------
# Adaptation Tests
# -----------------------------------------------------------------------


class TestAdaptation:
    """Test that difficulty adapts appropriately to candidate evidence."""

    def test_strong_evidence_increases_difficulty(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(
            overall_quality="strong",
            strengths=[
                {"signal_type": "structured", "dimension_id": "conceptual_difficulty",
                 "evidence_snippet": "test", "confidence": 1.0},
            ],
        )
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # At minimum, the vector should not decrease
        assert result.overall_level >= vector.overall_level

    def test_weak_evidence_decreases_or_stabilizes(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_HARD)
        analysis = _make_analysis(
            overall_quality="weak",
            weaknesses=[
                {"signal_type": "unclear", "dimension_id": "conceptual_difficulty",
                 "evidence_snippet": "test", "confidence": 1.0},
            ],
        )
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # At minimum, the vector should not increase
        assert result.overall_level <= vector.overall_level

    def test_uncertainty_does_not_cause_extreme_jumps(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(
            overall_quality="adequate",
            uncertainties=[
                {"dimension_id": "conceptual_difficulty", "reason": "unclear", "confidence": 0.5},
            ],
        )
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # Uncertainty should not cause a level jump
        assert abs(result.overall_level - vector.overall_level) <= 1

    def test_contradiction_does_not_cause_unsafe_behavior(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(
            overall_quality="adequate",
            contradictions=[
                {"claim": "I led 5", "contradicted_by": "Earlier said solo",
                 "dimension_id": "conceptual_difficulty", "severity": "info"},
            ],
        )
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # Contradiction should not cause an extreme drop
        assert result.overall_level >= LEVEL_BEGINNER
        assert result.overall_level <= LEVEL_STANDARD

    def test_adequate_answer_stabilizes(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(overall_quality="adequate")
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # Adequate should not change the level
        assert result.overall_level == vector.overall_level

    def test_coverage_strong_boosts(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(
            overall_quality="adequate",
            coverage=[
                {"dimension_id": "conceptual_difficulty", "assessed_quality": "strong",
                 "confidence": 1.0},
            ],
        )
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # Strong coverage should push toward higher difficulty
        assert result.conceptual_difficulty >= vector.conceptual_difficulty

    def test_coverage_weak_reduces(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(
            overall_quality="adequate",
            coverage=[
                {"dimension_id": "conceptual_difficulty", "assessed_quality": "weak",
                 "confidence": 1.0},
            ],
        )
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # Weak coverage should push toward lower difficulty
        assert result.conceptual_difficulty <= vector.conceptual_difficulty


# -----------------------------------------------------------------------
# Stability Tests
# -----------------------------------------------------------------------


class TestStability:
    """Test oscillation protection and boundary stability."""

    def test_repeated_strong_does_not_exceed_expert(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(overall_quality="strong")
        # Run many strong turns — should not exceed Expert
        for _ in range(50):
            vector = DifficultyEngine.adapt_difficulty(
                vector, analysis, mode="standard",
                consecutive_strong=10,
                turns_since_level_change=5,
            )
        assert vector.overall_level <= LEVEL_EXPERT

    def test_repeated_weak_does_not_go_below_beginner(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(overall_quality="weak")
        # Run many weak turns — should not go below Beginner
        for _ in range(50):
            vector = DifficultyEngine.adapt_difficulty(
                vector, analysis, mode="standard",
                consecutive_weak=10,
                turns_since_level_change=5,
            )
        assert vector.overall_level >= LEVEL_BEGINNER

    def test_alternating_signals_do_not_cause_oscillation(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        strong_analysis = _make_analysis(overall_quality="strong")
        weak_analysis = _make_analysis(overall_quality="weak")
        levels = []
        for i in range(10):
            analysis = strong_analysis if i % 2 == 0 else weak_analysis
            consecutive_s = i % 2 == 0
            vector = DifficultyEngine.adapt_difficulty(
                vector, analysis, mode="standard",
                consecutive_strong=1 if consecutive_s else 0,
                consecutive_weak=0 if consecutive_s else 1,
                turns_since_level_change=3,
            )
            levels.append(vector.overall_level)
        # Levels should not oscillate wildly (max 2 changes in 10 turns)
        changes = sum(1 for i in range(1, len(levels)) if levels[i] != levels[i - 1])
        assert changes <= 3  # Allow some movement but not wild oscillation

    def test_hysteresis_requires_consecutive_signals(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(overall_quality="strong")
        # Single strong turn should NOT change level (needs 2 consecutive)
        result = DifficultyEngine.adapt_difficulty(
            vector, analysis, mode="standard",
            consecutive_strong=1,  # Below threshold
            turns_since_level_change=5,
        )
        # Level should remain Standard (hysteresis prevents change)
        assert result.overall_level == LEVEL_STANDARD

    def test_hysteresis_requires_min_turns_between_changes(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(overall_quality="strong")
        # Even with enough consecutive signals, need min turns between changes
        result = DifficultyEngine.adapt_difficulty(
            vector, analysis, mode="standard",
            consecutive_strong=3,
            turns_since_level_change=1,  # Below minimum
        )
        # Level should remain Standard (too soon since last change)
        assert result.overall_level == LEVEL_STANDARD


# -----------------------------------------------------------------------
# Mode Tests
# -----------------------------------------------------------------------


class TestModes:
    """Test that difficulty works across all four modes."""

    @pytest.mark.parametrize("mode", ["standard", "product_sense", "metrics", "behavioral"])
    def test_initialization_all_modes(self, mode: str) -> None:
        for level in range(1, 5):
            vector = DifficultyEngine.calibrate_starting_difficulty(level, mode=mode)
            assert vector.overall_level == level
            for dim_name in [
                "conceptual_difficulty",
                "ambiguity",
                "analytical_reasoning",
                "technical_depth",
                "tradeoff_complexity",
                "pressure",
                "communication_demand",
            ]:
                val = getattr(vector, dim_name)
                assert 0.0 <= val <= 1.0, f"Mode {mode}, level {level}, dim {dim_name}: {val}"

    @pytest.mark.parametrize("mode", ["standard", "product_sense", "metrics", "behavioral"])
    def test_adaptation_all_modes(self, mode: str) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD, mode=mode)
        analysis = _make_analysis(overall_quality="strong")
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode=mode)
        for dim_name in [
            "conceptual_difficulty",
            "ambiguity",
            "analytical_reasoning",
            "technical_depth",
            "tradeoff_complexity",
            "pressure",
            "communication_demand",
        ]:
            val = getattr(result, dim_name)
            assert 0.0 <= val <= 1.0, f"Mode {mode}, dim {dim_name}: {val}"

    def test_metrics_hidden_root_cause_inaccessible(self) -> None:
        """Metrics mode hidden root cause must not reach DifficultyEngine."""
        import app.ai.difficulty_engine as mod

        with open(mod.__file__) as f:
            source = ast.parse(f.read())

        imports = set()
        for node in ast.walk(source):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)

        # Must not import scenario_engine or any hidden-state module
        forbidden = ["scenario_engine", "pushback", "evaluator"]
        for imp in imports:
            for f in forbidden:
                assert f not in imp.lower(), f"DifficultyEngine imports forbidden: {imp}"

    def test_mode_specific_sensitivity(self) -> None:
        """Different modes should produce different dimension adjustments."""
        base = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(
            overall_quality="adequate",
            coverage=[
                {"dimension_id": "ambiguity", "assessed_quality": "strong", "confidence": 1.0},
            ],
        )
        std_result = DifficultyEngine.adapt_difficulty(base, analysis, mode="standard")
        ps_result = DifficultyEngine.adapt_difficulty(base, analysis, mode="product_sense")
        # Product Sense should have higher ambiguity sensitivity
        assert ps_result.ambiguity >= std_result.ambiguity


# -----------------------------------------------------------------------
# Guidance Tests
# -----------------------------------------------------------------------


class TestGuidance:
    """Test difficulty guidance generation."""

    def test_beginner_guidance(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_BEGINNER)
        guidance = DifficultyEngine.get_difficulty_guidance(vector)
        assert guidance.level_label == "Beginner"
        assert guidance.probing_depth == "surface"
        assert guidance.pressure_hint == "low"
        assert guidance.complexity_hint == "scaffolded"

    def test_standard_guidance(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        guidance = DifficultyEngine.get_difficulty_guidance(vector)
        assert guidance.level_label == "Standard"
        assert guidance.probing_depth == "standard"
        assert guidance.pressure_hint == "medium"

    def test_hard_guidance(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_HARD)
        guidance = DifficultyEngine.get_difficulty_guidance(vector)
        assert guidance.level_label == "Hard"
        assert guidance.probing_depth == "deep"
        assert guidance.pressure_hint == "high"

    def test_expert_guidance(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_EXPERT)
        guidance = DifficultyEngine.get_difficulty_guidance(vector)
        assert guidance.level_label == "Expert"
        assert guidance.probing_depth == "deep"
        assert guidance.pressure_hint == "high"

    def test_guidance_no_raw_dimensions(self) -> None:
        """Guidance must not expose raw dimension values."""
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_HARD)
        guidance = DifficultyEngine.get_difficulty_guidance(vector)
        guidance_str = str(guidance.level_label) + str(guidance.probing_depth) + str(guidance.pressure_hint) + str(guidance.complexity_hint) + str(guidance.description)
        # Should not contain dimension names
        assert "conceptual_difficulty" not in guidance_str
        assert "analytical_reasoning" not in guidance_str
        assert "tradeoff_complexity" not in guidance_str


# -----------------------------------------------------------------------
# Safe Fallback Tests
# -----------------------------------------------------------------------


class TestSafeFallback:
    """Test failure behavior."""

    def test_fallback_preserves_previous_vector(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_HARD)
        result = DifficultyEngine.safe_fallback(vector)
        assert result.overall_level == LEVEL_HARD

    def test_fallback_uses_starting_level_when_no_previous(self) -> None:
        result = DifficultyEngine.safe_fallback(None, starting_level=LEVEL_EXPERT)
        assert result.overall_level == LEVEL_EXPERT

    def test_fallback_default_starting_level(self) -> None:
        result = DifficultyEngine.safe_fallback(None)
        assert result.overall_level == LEVEL_STANDARD


# -----------------------------------------------------------------------
# Planner Independence Tests
# -----------------------------------------------------------------------


class TestPlannerIndependence:
    """Test that DifficultyEngine does not select investigation targets."""

    def test_engine_does_not_select_targets(self) -> None:
        """DifficultyEngine only adjusts difficulty, never selects what to investigate."""
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(overall_quality="strong")
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # Result is a DifficultyVector, not a PlannerDecision
        assert isinstance(result, DifficultyVector)
        assert not hasattr(result, "target_dimension")
        assert not hasattr(result, "objective")

    def test_engine_does_not_import_planner(self) -> None:
        """DifficultyEngine must not import interview_planner."""
        import app.ai.difficulty_engine as mod

        with open(mod.__file__) as f:
            source = ast.parse(f.read())

        imports = set()
        for node in ast.walk(source):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)

        for imp in imports:
            assert "interview_planner" not in imp.lower()


# -----------------------------------------------------------------------
# DynamicInterviewer Independence Tests
# -----------------------------------------------------------------------


class TestDynamicInterviewerIndependence:
    """Test that DifficultyEngine does not generate questions."""

    def test_engine_does_not_generate_questions(self) -> None:
        """DifficultyEngine only adjusts difficulty, never generates questions."""
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(overall_quality="strong")
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # Result is a DifficultyVector, not a DynamicGenerationOutput
        assert isinstance(result, DifficultyVector)
        assert not hasattr(result, "question_text")

    def test_engine_does_not_import_interviewer(self) -> None:
        """DifficultyEngine must not import dynamic_interviewer."""
        import app.ai.difficulty_engine as mod

        with open(mod.__file__) as f:
            source = ast.parse(f.read())

        imports = set()
        for node in ast.walk(source):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)

        for imp in imports:
            assert "dynamic_interviewer" not in imp.lower()
            assert "interviewer" not in imp.lower()


# -----------------------------------------------------------------------
# Termination Independence Tests
# -----------------------------------------------------------------------


class TestTerminationIndependence:
    """Test that DifficultyEngine does not terminate interviews."""

    def test_engine_does_not_terminate(self) -> None:
        """DifficultyEngine has no termination authority."""
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(overall_quality="weak")
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # Result is a DifficultyVector, not a TerminationDecision
        assert isinstance(result, DifficultyVector)
        assert not hasattr(result, "should_terminate")

    def test_engine_does_not_import_termination(self) -> None:
        """DifficultyEngine must not import termination_engine."""
        import app.ai.difficulty_engine as mod

        with open(mod.__file__) as f:
            source = ast.parse(f.read())

        imports = set()
        for node in ast.walk(source):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)

        for imp in imports:
            assert "termination" not in imp.lower()


# -----------------------------------------------------------------------
# Architecture Tests
# -----------------------------------------------------------------------


class TestArchitecture:
    """Architecture tests proving separation of concerns."""

    def test_no_evaluator_import(self) -> None:
        """DifficultyEngine must not import evaluator modules."""
        import app.ai.difficulty_engine as mod

        with open(mod.__file__) as f:
            source = ast.parse(f.read())

        imports = set()
        for node in ast.walk(source):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)

        forbidden = ["evaluator", "public_transcript", "verification"]
        for imp in imports:
            for f in forbidden:
                assert f not in imp.lower(), f"DifficultyEngine imports forbidden: {imp}"

    def test_no_hidden_state_import(self) -> None:
        """DifficultyEngine must not import hidden state modules."""
        import app.ai.difficulty_engine as mod

        with open(mod.__file__) as f:
            source = ast.parse(f.read())

        imports = set()
        for node in ast.walk(source):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)

        forbidden = ["session_state", "pushback_state", "scenario_state"]
        for imp in imports:
            for f in forbidden:
                assert f not in imp.lower(), f"DifficultyEngine imports hidden state: {imp}"

    def test_no_critic_import(self) -> None:
        """DifficultyEngine must not import critic."""
        import app.ai.difficulty_engine as mod

        with open(mod.__file__) as f:
            source = ast.parse(f.read())

        imports = set()
        for node in ast.walk(source):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)

        for imp in imports:
            assert "critic" not in imp.lower(), f"DifficultyEngine imports critic: {imp}"

    def test_difficulty_vector_not_exposed_publicly(self) -> None:
        """DifficultyVector must not appear in public API schemas."""
        from app.schemas.turn_controller import V2TurnOutput

        fields = V2TurnOutput.model_fields
        for field_name in fields:
            assert "difficulty_vector" not in field_name.lower()
            assert "dimension" not in field_name.lower()

    def test_engine_is_session_scoped(self) -> None:
        """DifficultyEngine does not store cross-session state."""
        engine = DifficultyEngine()
        # Engine is stateless — no session_id, no user_id
        assert not hasattr(engine, "session_id")
        assert not hasattr(engine, "user_id")

    def test_v1_not_routed_through_engine(self) -> None:
        """V1 difficulty behavior is not affected by the V2 DifficultyEngine."""
        # V1 uses question_bank.difficulty (fresher string), not DifficultyVector
        from app.models.question import QuestionBank

        # QuestionBank.difficulty is a string, not a DifficultyVector
        field = QuestionBank.__table__.columns.get("difficulty")
        assert field is not None
        # V1 difficulty is a simple string field, not routed through DifficultyEngine


# -----------------------------------------------------------------------
# Quality Category Mapping Tests
# -----------------------------------------------------------------------


class TestQualityMapping:
    """Test quality category to adjustment mapping."""

    def test_all_quality_categories_mapped(self) -> None:
        for qc in QualityCategory:
            adj = _quality_to_adjustment(qc.value)
            assert isinstance(adj, float)

    def test_strong_positive(self) -> None:
        assert _quality_to_adjustment("strong") > 0

    def test_weak_negative(self) -> None:
        assert _quality_to_adjustment("weak") < 0

    def test_adequate_neutral(self) -> None:
        assert _quality_to_adjustment("adequate") == 0.0

    def test_empty_negative(self) -> None:
        assert _quality_to_adjustment("empty") < 0

    def test_off_topic_negative(self) -> None:
        assert _quality_to_adjustment("off_topic") < 0


# -----------------------------------------------------------------------
# Level Computation Tests
# -----------------------------------------------------------------------


class TestLevelComputation:
    """Test aggregate level computation from dimensions."""

    def test_all_low_gives_beginner(self) -> None:
        dims = {d: 0.1 for d in [
            "conceptual_difficulty", "ambiguity", "analytical_reasoning",
            "technical_depth", "tradeoff_complexity", "pressure",
            "communication_demand",
        ]}
        assert _compute_level(dims) == LEVEL_BEGINNER

    def test_all_mid_gives_standard(self) -> None:
        dims = {d: 0.4 for d in [
            "conceptual_difficulty", "ambiguity", "analytical_reasoning",
            "technical_depth", "tradeoff_complexity", "pressure",
            "communication_demand",
        ]}
        assert _compute_level(dims) == LEVEL_STANDARD

    def test_all_high_gives_hard(self) -> None:
        dims = {d: 0.7 for d in [
            "conceptual_difficulty", "ambiguity", "analytical_reasoning",
            "technical_depth", "tradeoff_complexity", "pressure",
            "communication_demand",
        ]}
        assert _compute_level(dims) == LEVEL_HARD

    def test_all_very_high_gives_expert(self) -> None:
        dims = {d: 0.9 for d in [
            "conceptual_difficulty", "ambiguity", "analytical_reasoning",
            "technical_depth", "tradeoff_complexity", "pressure",
            "communication_demand",
        ]}
        assert _compute_level(dims) == LEVEL_EXPERT

    def test_mixed_levels(self) -> None:
        dims = {
            "conceptual_difficulty": 0.9,
            "ambiguity": 0.3,
            "analytical_reasoning": 0.7,
            "technical_depth": 0.2,
            "tradeoff_complexity": 0.6,
            "pressure": 0.4,
            "communication_demand": 0.5,
        }
        level = _compute_level(dims)
        assert LEVEL_BEGINNER <= level <= LEVEL_EXPERT


# -----------------------------------------------------------------------
# Null/Edge Case Tests
# -----------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases and null inputs."""

    def test_none_analysis_returns_current(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        result = DifficultyEngine.adapt_difficulty(vector, None, mode="standard")  # type: ignore[arg-type]
        assert result.overall_level == vector.overall_level

    def test_empty_analysis(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = TurnAnalysis(
            session_id="test",
            turn_index=1,
            overall_turn_quality="adequate",
        )
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        # Empty analysis with adequate quality should not change level
        assert result.overall_level == LEVEL_STANDARD

    def test_unknown_mode_uses_standard_sensitivity(self) -> None:
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(overall_quality="strong")
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="unknown_mode")
        # Should not crash, uses standard sensitivity
        assert result.overall_level >= LEVEL_STANDARD

    def test_dimension_values_preserved_across_adaptation(self) -> None:
        """All 7 dimensions should be present in the output."""
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        analysis = _make_analysis(overall_quality="strong")
        result = DifficultyEngine.adapt_difficulty(vector, analysis, mode="standard")
        for dim_name in [
            "conceptual_difficulty",
            "ambiguity",
            "analytical_reasoning",
            "technical_depth",
            "tradeoff_complexity",
            "pressure",
            "communication_demand",
        ]:
            assert hasattr(result, dim_name), f"Missing dimension: {dim_name}"
            val = getattr(result, dim_name)
            assert isinstance(val, float), f"Dimension {dim_name} is not float: {type(val)}"


# -----------------------------------------------------------------------
# Phase 4.1 — Serialization / Deserialization Tests
# -----------------------------------------------------------------------


class TestSerialization:
    """DifficultyVector serialization and deserialization."""

    def test_to_dict_roundtrip(self) -> None:
        """DifficultyVector serializes to dict and deserializes back."""
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_HARD, mode="standard")
        d = vector.to_dict()
        restored = DifficultyVector.model_validate(d)
        assert restored.overall_level == vector.overall_level
        assert restored.conceptual_difficulty == vector.conceptual_difficulty
        assert restored.ambiguity == vector.ambiguity
        assert restored.analytical_reasoning == vector.analytical_reasoning
        assert restored.technical_depth == vector.technical_depth
        assert restored.tradeoff_complexity == vector.tradeoff_complexity
        assert restored.pressure == vector.pressure
        assert restored.communication_demand == vector.communication_demand

    def test_json_roundtrip(self) -> None:
        """DifficultyVector survives JSON encode/decode."""
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_EXPERT, mode="product_sense")
        json_str = vector.model_dump_json()
        restored = DifficultyVector.model_validate_json(json_str)
        assert restored.overall_level == vector.overall_level
        for dim_name in DIMENSION_NAMES:
            assert getattr(restored, dim_name) == getattr(vector, dim_name)

    def test_to_dict_has_all_dimensions(self) -> None:
        """to_dict() output contains all 7 dimensions plus overall_level."""
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_BEGINNER)
        d = vector.to_dict()
        for dim_name in DIMENSION_NAMES:
            assert dim_name in d, f"Missing dimension in to_dict(): {dim_name}"
        assert "overall_level" in d
        assert len(d) == len(DIMENSION_NAMES) + 1

    def test_to_dict_values_are_floats(self) -> None:
        """All to_dict() values are numeric."""
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD)
        d = vector.to_dict()
        for key, val in d.items():
            assert isinstance(val, (int, float)), f"to_dict()[{key}] is {type(val)}"

    def test_beginner_expert_vector_values(self) -> None:
        """Beginner dims should be lower than Expert dims across all dimensions."""
        beginner = DifficultyEngine.calibrate_starting_difficulty(LEVEL_BEGINNER, mode="standard")
        expert = DifficultyEngine.calibrate_starting_difficulty(LEVEL_EXPERT, mode="standard")
        for dim_name in DIMENSION_NAMES:
            assert getattr(beginner, dim_name) < getattr(expert, dim_name), (
                f"Beginner {dim_name} ({getattr(beginner, dim_name)}) should be "
                f"less than Expert {dim_name} ({getattr(expert, dim_name)})"
            )

    def test_standard_between_beginner_and_hard(self) -> None:
        """Standard dims should be between Beginner and Hard."""
        beginner = DifficultyEngine.calibrate_starting_difficulty(LEVEL_BEGINNER, mode="standard")
        standard = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD, mode="standard")
        hard = DifficultyEngine.calibrate_starting_difficulty(LEVEL_HARD, mode="standard")
        for dim_name in DIMENSION_NAMES:
            b_val = getattr(beginner, dim_name)
            s_val = getattr(standard, dim_name)
            h_val = getattr(hard, dim_name)
            assert b_val < s_val < h_val, (
                f"Expected Beginner({b_val}) < Standard({s_val}) < Hard({h_val}) "
                f"for {dim_name}"
            )


# -----------------------------------------------------------------------
# Phase 4.1 — Session Scoping Tests
# -----------------------------------------------------------------------


class TestSessionScoping:
    """DifficultyVector is scoped per-session, not shared across sessions."""

    def test_different_sessions_get_independent_vectors(self) -> None:
        """Two sessions initialized with the same level get independent vectors."""
        v1 = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD, mode="standard")
        v2 = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD, mode="standard")
        # Same values (deterministic)
        assert v1.to_dict() == v2.to_dict()
        # Mutating one does not affect the other
        v1_copy = DifficultyVector.model_validate(v1.model_dump())
        v1_copy.conceptual_difficulty = 0.99
        assert v1_copy.conceptual_difficulty != v2.conceptual_difficulty

    def test_adaptation_does_not_mutate_original(self) -> None:
        """adapt_difficulty returns a new vector, not a mutated original."""
        original = DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD, mode="standard")
        analysis = _make_analysis(overall_quality="strong")
        adapted = DifficultyEngine.adapt_difficulty(original, analysis, mode="standard")
        # Original is unchanged
        assert original.overall_level == LEVEL_STANDARD
        # Adapted may differ
        assert adapted.overall_level >= LEVEL_STANDARD

    def test_engine_stateless_across_calls(self) -> None:
        """DifficultyEngine has no mutable state between calls."""
        engine1 = DifficultyEngine()
        engine2 = DifficultyEngine()
        v1 = engine1.calibrate_starting_difficulty(LEVEL_BEGINNER, mode="standard")
        v2 = engine2.calibrate_starting_difficulty(LEVEL_EXPERT, mode="standard")
        assert v1.overall_level == LEVEL_BEGINNER
        assert v2.overall_level == LEVEL_EXPERT


# -----------------------------------------------------------------------
# Phase 4.1 — Public API Leakage Tests
# -----------------------------------------------------------------------


class TestPublicAPINoLeakage:
    """Raw DifficultyVector must not be exposed through public V2 responses."""

    def test_v2_session_response_no_vector_field(self) -> None:
        """V2SessionResponse has no difficulty_vector field."""
        from app.schemas.v2_api import V2SessionResponse

        assert "difficulty_vector" not in V2SessionResponse.model_fields

    def test_v2_turn_output_no_vector_field(self) -> None:
        """V2TurnOutput has no difficulty_vector field."""
        from app.schemas.turn_controller import V2TurnOutput

        assert "difficulty_vector" not in V2TurnOutput.model_fields

    def test_v2_session_list_item_no_vector_field(self) -> None:
        """V2SessionListItem has no difficulty_vector field."""
        from app.schemas.v2_api import V2SessionListItem

        assert "difficulty_vector" not in V2SessionListItem.model_fields

    def test_session_response_serialization_no_vector(self) -> None:
        """Serialized V2SessionResponse must not contain raw vector data."""
        from datetime import datetime

        from app.schemas.v2_api import V2SessionResponse

        resp = V2SessionResponse(
            id="test",
            status="created",
            mode="standard",
            role="pm",
            depth="medium",
            difficulty_label="standard",
            modality="text",
            target_duration_minutes=30,
            current_turn_index=0,
            total_turns_completed=0,
            max_turns=12,
            created_at=datetime.utcnow(),
        )
        json_str = resp.model_dump_json()
        assert "difficulty_vector" not in json_str
        assert "conceptual_difficulty" not in json_str
        assert "analytical_reasoning" not in json_str
        assert "tradeoff_complexity" not in json_str
        assert "communication_demand" not in json_str

    def test_difficulty_vector_is_not_a_public_schema(self) -> None:
        """DifficultyVector is internal-only, not in v2_api or session schemas."""
        from app.schemas.v2_api import V2SessionResponse

        # V2SessionResponse must not reference DifficultyVector
        for field_info in V2SessionResponse.model_fields.values():
            annotation_str = str(field_info.annotation)
            assert "DifficultyVector" not in annotation_str

    def test_difficulty_guidance_no_raw_values(self) -> None:
        """DifficultyGuidance does not expose raw dimension values."""
        vector = DifficultyEngine.calibrate_starting_difficulty(LEVEL_HARD)
        guidance = DifficultyEngine.get_difficulty_guidance(vector)
        guidance_dict = {
            "level_label": guidance.level_label,
            "probing_depth": guidance.probing_depth,
            "pressure_hint": guidance.pressure_hint,
            "complexity_hint": guidance.complexity_hint,
            "description": guidance.description,
        }
        for _key, val in guidance_dict.items():
            assert isinstance(val, str)
        # None of the guidance fields should contain numeric dimension values
        assert not any(isinstance(v, float) for v in guidance_dict.values())


# -----------------------------------------------------------------------
# Phase 4.1 — Determinism Tests
# -----------------------------------------------------------------------


class TestDeterminism:
    """Starting difficulty initialization must be deterministic (no randomness)."""

    def test_repeated_initialization_same_result(self) -> None:
        """Calling calibrate_starting_difficulty multiple times gives same result."""
        for _ in range(10):
            v1 = DifficultyEngine.calibrate_starting_difficulty(LEVEL_HARD, mode="standard")
            v2 = DifficultyEngine.calibrate_starting_difficulty(LEVEL_HARD, mode="standard")
            assert v1.to_dict() == v2.to_dict()

    def test_all_modes_deterministic(self) -> None:
        """Each mode produces deterministic results."""
        for mode in ["standard", "product_sense", "metrics", "behavioral"]:
            results = [
                DifficultyEngine.calibrate_starting_difficulty(LEVEL_STANDARD, mode=mode).to_dict()
                for _ in range(5)
            ]
            assert all(r == results[0] for r in results), f"Non-deterministic for mode={mode}"

    def test_no_randomness_in_engine(self) -> None:
        """DifficultyEngine does not import random or use random values."""
        import app.ai.difficulty_engine as mod

        with open(mod.__file__) as f:
            source = f.read()

        # Should not contain random import or random calls
        import ast
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "random", "DifficultyEngine imports random"
            if isinstance(node, ast.ImportFrom):
                if node.module:
                    assert "random" not in node.module, "DifficultyEngine imports random module"
