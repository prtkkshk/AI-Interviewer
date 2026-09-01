"""Pure deterministic transition logic for interview coverage and plan state.

Model classifies (CoverageClassificationResult), Code decides (apply_coverage_decision).
Decoupled from any framework or database types for fast, 100% offline unit testing.

Difficulty adaptation is delegated to DifficultyEngine (Phase 4.1).
This module only tracks consecutive strong/weak counters for oscillation protection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from app.schemas.interview_plan import (
    CoverageClassificationResult,
    CoverageStatus,
    DimensionCoverage,
    InterviewPlanState,
)


def get_relevant_dimension_ids(role: str, mode: str | None = None) -> list[str]:
    """Returns list of dimension IDs relevant to the given role and interview mode."""
    rubric_dir = Path(__file__).resolve().parent.parent / "content" / "rubrics"
    dimension_ids: list[str] = []

    # Universal dimensions apply to all
    univ_file = rubric_dir / "universal.yaml"
    if univ_file.exists():
        data = yaml.safe_load(univ_file.read_text(encoding="utf-8")) or {}
        for d in data.get("dimensions", []):
            dimension_ids.append(d["id"])

    # Role-specific dimensions
    norm_role = role.lower().replace("-", "_").replace(" ", "_")
    role_file = rubric_dir / f"{norm_role}.yaml"
    if role_file.exists():
        data = yaml.safe_load(role_file.read_text(encoding="utf-8")) or {}
        for d in data.get("dimensions", []):
            if d["id"] not in dimension_ids:
                dimension_ids.append(d["id"])

    # If role is ai_pm, also include standard pm dimensions if not present
    if norm_role == "ai_pm":
        pm_file = rubric_dir / "pm.yaml"
        if pm_file.exists():
            data = yaml.safe_load(pm_file.read_text(encoding="utf-8")) or {}
            for d in data.get("dimensions", []):
                if d["id"] not in dimension_ids:
                    dimension_ids.append(d["id"])

    return dimension_ids


def initialize_plan_for_session(role: str, mode: str, target_turns: int = 5) -> InterviewPlanState:
    """Initializes a new InterviewPlanState with unprobed coverage for all relevant dimensions."""
    dim_ids = get_relevant_dimension_ids(role, mode)
    coverage: dict[str, DimensionCoverage] = {
        dim_id: DimensionCoverage(status=CoverageStatus.UNPROBED, turns=[]) for dim_id in dim_ids
    }
    return InterviewPlanState(
        coverage=coverage,
        asked_fingerprints=[],
        difficulty_level=1,
        turns_remaining_target=target_turns,
        rolling_summary="",
        consecutive_strong_turns=0,
        consecutive_weak_turns=0,
        total_turns_covered=0,
    )


_CANONICAL_ALIASES: dict[str, str] = {
    "ml_llm_concept_fluency": "ml_concept_fluency",
    "ml_concept_fluency": "ml_concept_fluency",
    "ml_fluency": "ml_concept_fluency",
    "ml_concepts": "ml_concept_fluency",
    "ml_llm_concepts": "ml_concept_fluency",
    "failure_mode_guardrail_awareness": "failure_mode_awareness",
    "failure_mode_awareness": "failure_mode_awareness",
    "failure_modes": "failure_mode_awareness",
    "failure_mode": "failure_mode_awareness",
    "guardrails": "failure_mode_awareness",
    "guardrail_awareness": "failure_mode_awareness",
    "ai_feasibility_awareness": "ai_feasibility_awareness",
    "ai_feasibility": "ai_feasibility_awareness",
    "feasibility": "ai_feasibility_awareness",
    "evaluation_thinking": "evaluation_thinking",
    "evaluation": "evaluation_thinking",
    "problem_framing": "problem_framing",
    "user_understanding": "user_understanding",
    "user_empathy": "user_understanding",
    "prioritization_logic": "prioritization_logic",
    "prioritization": "prioritization_logic",
    "tradeoff_awareness": "tradeoff_awareness",
    "tradeoffs": "tradeoff_awareness",
    "tradeoff": "tradeoff_awareness",
    "metric_literacy": "metric_literacy",
    "metrics": "metric_literacy",
    "structure": "structure",
    "communication": "communication",
    "relevance": "relevance",
    "specificity": "specificity",
    "reasoning": "reasoning",
    "evidence": "evidence",
    "impact": "impact",
}


def normalize_dimension_id(
    raw_dim_id: str, available_dims: set[str] | dict[str, Any]
) -> str | None:
    """Normalize a raw dimension ID string to match tracked rubric dimensions."""
    if not raw_dim_id or not raw_dim_id.strip():
        return None
    available_set = (
        set(available_dims.keys())
        if isinstance(available_dims, dict)
        else (set(available_dims) if not isinstance(available_dims, set) else available_dims)
    )

    # 1. Exact match
    if raw_dim_id in available_set:
        return raw_dim_id

    # 2. Normalized key match (lowercase, replace spaces, dashes, slashes)
    cleaned = (
        raw_dim_id.lower()
        .strip()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )
    norm_map = {
        k.lower().strip().replace(" ", "_").replace("-", "_").replace("/", "_"): k
        for k in available_set
    }
    if cleaned in norm_map:
        return norm_map[cleaned]

    # 3. Canonical alias lookup
    if cleaned in _CANONICAL_ALIASES:
        canonical = _CANONICAL_ALIASES[cleaned]
        if canonical in available_set:
            return canonical

    return None


def apply_coverage_decision(
    current_plan: InterviewPlanState,
    classification: CoverageClassificationResult,
    turn_index: int,
) -> InterviewPlanState:
    """Pure deterministic transition function that applies classifier output to interview plan.

    Invariants:
    1. Only targeted dimensions have their status updated and turn index recorded.
    2. Probed strong status is protected from accidental downgrades by single ambiguous turns.
    3. Adaptive difficulty adjusts on 2 consecutive strong (step up) or 2 consecutive weak (step down).
    4. turns_remaining_target decrements cleanly towards 0.
    """
    new_plan = current_plan.model_copy(deep=True)

    for item in classification.targeted_dimensions:
        raw_dim_id = (item.dimension_id or "").strip()
        dim_id = normalize_dimension_id(raw_dim_id, new_plan.coverage)
        if dim_id is None:
            # The classifier named a dimension that is not in this session's
            # rubric. It cannot be scored later, and silently adding it would
            # inflate the coverage denominator, so drop it. Normalized aliases
            # (spaces / hyphens / case / shorthands) still resolve via normalize_dimension_id.
            continue

        dim_cov = new_plan.coverage[dim_id]
        if turn_index not in dim_cov.turns:
            dim_cov.turns.append(turn_index)

        quality = item.assessed_quality.lower().strip()
        if quality == "strong":
            dim_cov.status = CoverageStatus.PROBED_STRONG
        elif quality == "adequate":
            if dim_cov.status != CoverageStatus.PROBED_STRONG:
                dim_cov.status = CoverageStatus.PROBED_ADEQUATE
        elif quality == "weak":
            if dim_cov.status in (CoverageStatus.UNPROBED, CoverageStatus.PROBED_WEAK):
                dim_cov.status = CoverageStatus.PROBED_WEAK

        if item.evidence_snippet:
            dim_cov.last_evidence_snippet = item.evidence_snippet
        if item.reasoning:
            dim_cov.last_assessment_note = item.reasoning

    # Track consecutive strong/weak turns for DifficultyEngine oscillation protection.
    # Difficulty level adaptation is delegated to DifficultyEngine (Phase 4.1).
    turn_qual = classification.turn_quality.lower().strip()
    if turn_qual == "strong":
        new_plan.consecutive_strong_turns += 1
        new_plan.consecutive_weak_turns = 0
    elif turn_qual == "weak":
        new_plan.consecutive_weak_turns += 1
        new_plan.consecutive_strong_turns = 0
    else:
        new_plan.consecutive_strong_turns = 0
        new_plan.consecutive_weak_turns = 0

    new_plan.turns_remaining_target = max(0, new_plan.turns_remaining_target - 1)
    new_plan.total_turns_covered += 1

    return new_plan


# Dimensions that are exercised by almost any structured answer. When choosing
# the next dimension to advance to, these are lower priority than role/mode
# competencies that only surface if the interviewer deliberately probes them.
_GENERIC_DIMENSIONS = frozenset(
    {"structure", "communication", "relevance", "specificity", "reasoning"}
)


def select_next_coverage_target(plan: InterviewPlanState) -> str | None:
    """Deterministically pick the highest-value dimension to probe next.

    Pure function — no LLM, no framework. Priority order:
      1. ``probed_weak`` dimensions (re-probe to lift the weak signal)
      2. ``unprobed`` dimensions
      3. ``probed_adequate`` dimensions (deepen toward strong)
    ``probed_strong`` dimensions are never returned — they are sufficiently
    covered and re-probing them wastes turns. Within a tier, role/mode-specific
    competencies come before the generic always-on dimensions, then insertion
    order (universal rubric, then role rubric) breaks remaining ties.

    Returns ``None`` when every dimension is already ``probed_strong`` (or the
    plan tracks no dimensions), meaning there is nothing left to advance to.
    """
    tiers: tuple[CoverageStatus, ...] = (
        CoverageStatus.PROBED_WEAK,
        CoverageStatus.UNPROBED,
        CoverageStatus.PROBED_ADEQUATE,
    )
    for status in tiers:
        in_tier = [d for d, c in plan.coverage.items() if c.status == status]
        if not in_tier:
            continue
        specific = [d for d in in_tier if d not in _GENERIC_DIMENSIONS]
        return (specific or in_tier)[0]
    return None
