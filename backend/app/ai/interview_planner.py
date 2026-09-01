"""V2 InterviewPlanner — decides WHAT to investigate next.

The Planner owns:
- selecting the next investigation target
- prioritizing uncovered/weak competencies
- responding to emergent targets
- deciding whether to deepen an existing topic
- selecting an appropriate probing policy
- balancing planned blueprint coverage vs emergent investigation
- considering remaining interview budget
- preventing redundant investigation
- maintaining WHAT-vs-HOW separation

The Planner does NOT:
- generate question wording
- generate candidate-facing text
- call the interviewer
- perform final termination
- evaluate candidate performance
- access evaluator internals
- access hidden Metrics root cause

Design constraints:
- Deterministic priority framework for most decisions.
- LLM used only for ambiguous target selection among competing valid options.
- MockProvider compatible for tests.
- Provider abstraction preserved.
- Feature-flagged behind v2_planner_enabled.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, active_session_id, instrumented_call
from app.ai.sanitize import UNTRUSTED_DATA_RULE
from app.config import get_settings
from app.schemas.interview_budget import InterviewBudget
from app.schemas.interview_plan import CoverageStatus, InterviewPlanState, ObjectivePhase
from app.schemas.planner_decision import (
    PlannerDecision,
    PlannerDecisionInput,
    ProbingPolicy,
)
from app.schemas.turn_analysis import TurnAnalysis

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM output schema — matches the prompt's requested JSON structure
# ---------------------------------------------------------------------------


class _PlannerProbingPolicy(BaseModel):
    depth: str = "standard"
    max_follow_ups: int = 1
    require_evidence: bool = True
    allow_hypothetical: bool = True
    pressure_level: str = "medium"


class _PlannerLLMOutput(BaseModel):
    """Structured output from the planner LLM call."""

    target_dimension: str
    objective: str
    rationale: str
    desired_depth: str = "standard"
    probing_policy: _PlannerProbingPolicy = _PlannerProbingPolicy()
    estimated_turns_needed: int = 1
    budget_impact: str = "low"


# ---------------------------------------------------------------------------
# Fallback result
# ---------------------------------------------------------------------------


def _fallback_decision(
    *,
    target_dimension: str = "",
    objective: str = "Continue general coverage",
    rationale: str = "planner_fallback",
    origin: str = "planned",
    model: str = "",
    prompt_version: int = 1,
    latency_ms: int = 0,
) -> PlannerDecision:
    """Produce a safe fallback PlannerDecision when planning fails."""
    return PlannerDecision(
        target_dimension=target_dimension,
        objective=objective,
        rationale=rationale,
        origin=origin,  # type: ignore[arg-type]
        desired_depth="surface",
        probing_policy=ProbingPolicy(depth="surface", max_follow_ups=0),
        estimated_turns_needed=1,
        budget_impact="low",
        planner_model=model,
        planner_prompt_version=prompt_version,
        decided_at=datetime.now(UTC).isoformat(),
    )


# ---------------------------------------------------------------------------
# Deterministic priority engine
# ---------------------------------------------------------------------------


_GENERIC_DIMENSIONS = frozenset(
    {"structure", "communication", "relevance", "specificity", "reasoning"}
)


def _get_coverage_status_for_dim(
    plan: InterviewPlanState, dim_id: str
) -> CoverageStatus:
    """Get the coverage status for a dimension from the plan."""
    cov = plan.coverage.get(dim_id)
    if cov is None:
        return CoverageStatus.UNPROBED
    return cov.status


def _prioritize_candidates(
    *,
    analysis: TurnAnalysis,
    plan: InterviewPlanState,
    blueprint_competencies: list[str],
    blueprint_priorities: dict[str, float],
    candidate_gaps: list[dict[str, Any]],
    dedup_targets: list[str],
    all_dimensions: list[str],
) -> list[dict[str, Any]]:
    """Deterministic priority ranking of investigation targets.

    Returns a list of candidate targets sorted by priority (highest first).
    Each candidate is a dict with:
      - dimension_id: str
      - priority_score: float (higher = more important)
      - reason: str
      - origin: str ("planned" | "emergent")
      - probing_hint: str (default probing approach)
    """
    candidates: list[dict[str, Any]] = []

    # Build lookup structures
    weak_dims = set()
    uncertain_dims = set()
    strong_dims = set()
    emergent_map: dict[str, float] = {}

    for item in analysis.coverage_classifications:
        if item.assessed_quality == "weak":
            weak_dims.add(item.dimension_id)
        elif item.assessed_quality == "strong":
            strong_dims.add(item.dimension_id)
        # adequate = already probed, don't add to weak or strong

    for u in analysis.uncertainty_signals:
        uncertain_dims.add(u.dimension_id)

    for et in analysis.emergent_targets:
        # Keep the highest suggested_priority if duplicate
        current = emergent_map.get(et.dimension_id, 0.0)
        if et.suggested_priority > current:
            emergent_map[et.dimension_id] = et.suggested_priority

    # Build gap lookup
    gap_map: dict[str, float] = {}
    for gap in candidate_gaps:
        dim = gap.get("dimension_id", "")
        severity = gap.get("severity", 0.5)
        gap_map[dim] = max(gap_map.get(dim, 0.0), severity)

    # Score each candidate dimension
    for dim_id in all_dimensions:
        coverage = _get_coverage_status_for_dim(plan, dim_id)
        is_emergent = dim_id in emergent_map
        emergent_priority = emergent_map.get(dim_id, 0.0)
        is_deduped = dim_id in dedup_targets
        is_weak = dim_id in weak_dims
        is_uncertain = dim_id in uncertain_dims
        gap_severity = gap_map.get(dim_id, 0.0)
        bp_priority = blueprint_priorities.get(dim_id, 1.0)

        # Skip dimensions with strong evidence unless there's an emergent reason
        if coverage == CoverageStatus.PROBED_STRONG and not is_emergent:
            continue

        score = 0.0
        reason = ""
        origin = "planned"
        probing_hint = "standard"

        # 1. Urgent emergent target (priority > 7)
        if is_emergent and emergent_priority > 7.0:
            score = 100.0 + emergent_priority
            reason = f"Urgent emergent target (priority={emergent_priority})"
            origin = "emergent"
            probing_hint = "deep"

        # 2. Contradiction (if this dimension had a contradiction this turn)
        elif any(
            c.dimension_id == dim_id for c in analysis.contradiction_flags
        ):
            score = 90.0
            reason = "Unresolved contradiction requires investigation"
            probing_hint = "challenge"

        # 3. High-priority gap from blueprint
        elif gap_severity > 0.7 and bp_priority > 5.0:
            score = 70.0 + gap_severity * 10.0 + bp_priority
            reason = f"High-priority candidate gap (severity={gap_severity:.1f})"
            probing_hint = "clarify"

        # 4. Moderate gap
        elif gap_severity > 0.5:
            score = 50.0 + gap_severity * 10.0
            reason = f"Candidate gap (severity={gap_severity:.1f})"
            probing_hint = "clarify"

        # 5. Weak/uncertain dimension
        elif is_weak or is_uncertain:
            score = 40.0 + (2.0 if is_weak else 1.0)
            reason = "Weak or uncertain coverage in prior turn"
            probing_hint = "deepen" if is_weak else "clarify"

        # 6. Unprobed dimension with high blueprint priority
        elif coverage == CoverageStatus.UNPROBED and bp_priority > 3.0:
            score = 30.0 + bp_priority
            reason = "Unprobed dimension with high blueprint priority"
            probing_hint = "standard"

        # 7. Unprobed dimension (domain-specific competencies prioritized over generic ones)
        elif coverage == CoverageStatus.UNPROBED:
            is_generic = dim_id in _GENERIC_DIMENSIONS
            score = 15.0 if is_generic else 25.0
            reason = "Unprobed dimension"
            probing_hint = "standard"

        # 8. Adequate but could deepen
        elif coverage == CoverageStatus.PROBED_ADEQUATE and bp_priority > 4.0:
            score = 10.0 + bp_priority
            reason = "Adequate coverage; deeper investigation valuable"
            probing_hint = "deepen"

        # 9. Emergent low priority
        elif is_emergent:
            score = 5.0 + emergent_priority
            reason = f"Emergent target (priority={emergent_priority})"
            origin = "emergent"
            probing_hint = "explore"

        # 10. Weak adequate with high priority
        elif coverage == CoverageStatus.PROBED_ADEQUATE:
            score = 3.0 + bp_priority * 0.5
            reason = "General coverage continuation"
            probing_hint = "standard"

        # Deduplication penalty: reduce score if we recently investigated this target
        if is_deduped:
            score *= 0.5  # Half the score for recently investigated targets

        if score > 0:
            candidates.append(
                {
                    "dimension_id": dim_id,
                    "priority_score": score,
                    "reason": reason,
                    "origin": origin,
                    "probing_hint": probing_hint,
                }
            )

    # Sort by priority score descending
    candidates.sort(key=lambda c: c["priority_score"], reverse=True)
    return candidates


def _build_planner_input_data(
    input_data: PlannerDecisionInput,
) -> dict[str, Any]:
    """Extract and prepare data for the planner's deterministic and LLM decisions."""
    plan = InterviewPlanState.model_validate(input_data.interview_plan)
    analysis = TurnAnalysis.model_validate(input_data.turn_analysis)
    budget = InterviewBudget.model_validate(input_data.budget_state)

    # Extract blueprint info from interview plan or use defaults
    coverage = plan.coverage
    all_dims = list(coverage.keys()) if coverage else []

    # Extract dedup targets from asked fingerprints
    dedup_targets = [
        fp.question_text for fp in plan.asked_fingerprints
    ]

    return {
        "plan": plan,
        "analysis": analysis,
        "budget": budget,
        "all_dims": all_dims,
        "dedup_targets": dedup_targets,
        "role": input_data.role,
        "mode": input_data.mode,
        "current_turn_index": input_data.current_turn_index,
    }


# ---------------------------------------------------------------------------
# Main planning function
# ---------------------------------------------------------------------------


async def plan_next_investigation(
    provider: LLMProvider,
    input_data: PlannerDecisionInput,
    *,
    session_id: str | None = None,
) -> PlannerDecision:
    """Plan the next investigation target.

    This is the single entry point for V2 planning. It:
    1. Runs deterministic priority ranking.
    2. If the top candidate is clear, uses it directly.
    3. If multiple candidates are close, uses LLM to disambiguate.
    4. Produces a PlannerDecision (WHAT, not HOW).

    The PlannerDecision output is internal state — it feeds the
    DynamicInterviewer (when implemented) but must never reach the
    evaluator or PublicTranscript.
    """
    settings = get_settings()
    model = settings.resolved_model_for_role(settings.v2_model_roles.planner_advisor)

    data = _build_planner_input_data(input_data)
    plan = data["plan"]
    analysis = data["analysis"]
    budget = data["budget"]
    all_dims = data["all_dims"]

    # Extract blueprint priorities and gaps
    blueprint_priorities: dict[str, float] = {}
    candidate_gaps: list[dict[str, Any]] = []

    # Coverage state from the plan may contain blueprint priority info
    # Currently not used for prioritization; placeholder for future blueprint integration.

    # Build prioritized candidates deterministically
    candidates = _prioritize_candidates(
        analysis=analysis,
        plan=plan,
        blueprint_competencies=[],
        blueprint_priorities=blueprint_priorities,
        candidate_gaps=candidate_gaps,
        dedup_targets=data["dedup_targets"],
        all_dimensions=all_dims,
    )

    # Budget-aware constraint
    budget_constraints = _apply_budget_constraints(candidates, budget)

    # Determine next objective phase and apply phase-specific constraints
    next_objective_phase = _determine_next_objective_phase(plan, budget, analysis)
    plan.objective_phase = next_objective_phase
    budget_constraints = _apply_objective_phase_constraints(
        budget_constraints, plan, budget, next_objective_phase
    )

    if not budget_constraints:
        # No valid targets remain — produce a fallback
        return _fallback_decision(
            rationale="no_valid_targets_remaining",
            model=model,
        )

    # Determine if we can use deterministic selection or need LLM disambiguation
    top = budget_constraints[0]

    # If top score is clearly dominant (>20 points above next), use it directly
    if len(budget_constraints) < 2 or (
        top["priority_score"] - budget_constraints[1]["priority_score"] > 20.0
    ):
        decision = _build_decision_from_candidate(
            top,
            plan=plan,
            analysis=analysis,
            model=model,
            budget=budget,
            objective_phase=next_objective_phase,
        )
    else:
        # Multiple close candidates — use LLM to disambiguate
        decision = await _llm_disambiguate(
            provider,
            budget_constraints[:5],  # Top 5 candidates
            input_data=input_data,
            plan=plan,
            analysis=analysis,
            model=model,
            budget=budget,
            session_id=session_id or input_data.session_id,
            objective_phase=next_objective_phase,
        )

    return decision


def _classify_budget_pressure(budget: InterviewBudget) -> str:
    """Classify current budget pressure into a zone.

    Returns one of: 'ample', 'moderate', 'tight', 'critical'.

    This is the single source of truth for budget-pressure classification
    used by target prioritization and probing-policy adjustment.
    """
    if budget.is_turn_budget_exhausted or budget.is_over_hard_max:
        return "critical"

    remaining = budget.remaining_minutes
    progress = budget.progress_ratio

    # Tight: less than 25% time remaining OR past target time
    if remaining < (budget.hard_max_minutes * 0.25) or budget.is_over_target:
        return "tight"

    # Moderate: less than 50% time remaining OR past 60% of target
    if remaining < (budget.hard_max_minutes * 0.50) or progress >= 0.6:
        return "moderate"

    return "ample"


def _apply_budget_constraints(
    candidates: list[dict[str, Any]],
    budget: InterviewBudget,
) -> list[dict[str, Any]]:
    """Apply budget constraints to candidate targets.

    Budget awareness means: choose the highest-value next investigation
    compatible with the remaining budget. It does NOT mean terminate.

    Budget pressure zones (4.3.3):
      - ample: no constraints; deep probing and emergent targets allowed
      - moderate: penalize low-priority items; reduce emergent priority
      - tight: strongly penalize low-priority, deep, and emergent; protect
        unprobed critical dimensions
      - critical: severe penalty on everything; only contradictions and
        urgent gaps survive at reduced weight
    """
    pressure = _classify_budget_pressure(budget)

    if pressure == "critical":
        # Severe penalty on everything — only contradictions survive
        for c in candidates:
            if c.get("reason", "").startswith("Unresolved contradiction"):
                c["priority_score"] *= 0.5  # still penalized but highest
            else:
                c["priority_score"] *= 0.1
        return candidates

    if pressure == "tight":
        for c in candidates:
            # Strong penalty for deep probing — use surface/standard
            if c.get("probing_hint") in ("deep", "challenge"):
                c["priority_score"] *= 0.4
            # Penalize low-priority items severely
            elif c["priority_score"] < 30.0 or c.get("origin") == "emergent" and c["priority_score"] < 50.0:
                c["priority_score"] *= 0.3
            else:
                c["priority_score"] *= 0.7
        return candidates

    if pressure == "moderate":
        for c in candidates:
            # Reduce urgency for low-priority items
            if c["priority_score"] < 20.0:
                c["priority_score"] *= 0.5
            # Slightly penalize deep probing to prefer breadth
            elif c.get("probing_hint") == "deep" and c["priority_score"] < 50.0:
                c["priority_score"] *= 0.8
            # Penalize low-priority emergent targets
            elif c.get("origin") == "emergent" and c["priority_score"] < 15.0:
                c["priority_score"] *= 0.5
        return candidates

    # ample: no constraints
    return candidates


# ---------------------------------------------------------------------------
# Objective Phase Progression (4.3.4)
# ---------------------------------------------------------------------------
#
# Depth-aware deterministic progression through interview objectives:
#   baseline -> breadth -> deep_probe -> weakness_re_probe -> stress_test -> close
#
# Short depth: prioritize critical JD coverage, limit follow-ups/emergent exploration
# Medium depth: broader coverage, limited weakness re-probing
# Complete/Expert: sustained probing, systematic weakness re-probing, emergent targets, stress-test depth
# Close phase prevents ordinary new-target selection.
# ---------------------------------------------------------------------------


def _compute_coverage_stats(plan: InterviewPlanState) -> dict[str, int]:
    """Compute coverage statistics from the plan."""
    stats = {
        "unprobed": 0,
        "probed_weak": 0,
        "probed_adequate": 0,
        "probed_strong": 0,
        "total": len(plan.coverage),
    }
    for cov in plan.coverage.values():
        if cov.status == CoverageStatus.UNPROBED:
            stats["unprobed"] += 1
        elif cov.status == CoverageStatus.PROBED_WEAK:
            stats["probed_weak"] += 1
        elif cov.status == CoverageStatus.PROBED_ADEQUATE:
            stats["probed_adequate"] += 1
        elif cov.status == CoverageStatus.PROBED_STRONG:
            stats["probed_strong"] += 1
    return stats


def _determine_next_objective_phase(
    plan: InterviewPlanState,
    budget: InterviewBudget | None,
    analysis: TurnAnalysis,
) -> ObjectivePhase:
    """Determine the next objective phase based on depth, budget, coverage, weakness, and evidence.

    This is a pure deterministic function — no LLM calls. The phase progression is:
    baseline -> breadth -> deep_probe -> weakness_re_probe -> stress_test -> close

    Depth-specific behavior:
    - Short: baseline -> breadth -> deep_probe -> close (skips weakness_re_probe, stress_test)
    - Medium: baseline -> breadth -> deep_probe -> weakness_re_probe -> close (skips stress_test)
    - Complete/Expert: full progression including stress_test

    Budget pressure accelerates progression toward close.
    """
    current_phase = plan.objective_phase
    depth = budget.depth if budget else "medium"
    stats = _compute_coverage_stats(plan)

    # Count weak dimensions that need re-probing
    weak_count = stats["probed_weak"]
    unprobed_count = stats["unprobed"]
    strong_count = stats["probed_strong"]
    total_probed = stats["total"] - unprobed_count

    # Budget pressure classification
    pressure = "ample"
    if budget:
        pressure = _classify_budget_pressure(budget)

    # Evidence sufficiency: at least one strong AND no unprobed OR all probed adequate+
    evidence_sufficient = (
        strong_count > 0
        and (unprobed_count == 0 or (weak_count == 0 and unprobed_count == 0))
    )

    # Check if we're in a mode that allows weakness re-probe / stress test
    allows_weakness_re_probe = depth in ("medium", "complete", "expert")
    allows_stress_test = depth in ("complete", "expert")
    # DEEP_PROBE is always allowed (all depths do deep probing of weak areas)
    allows_deep_probe = True

    # Determine next phase based on current phase and conditions
    # The logic is: advance when current phase's goals are met, or when budget forces it

    if current_phase == ObjectivePhase.BASELINE:
        # Baseline: establish initial coverage on at least one dimension
        if total_probed >= 1:
            return ObjectivePhase.BREADTH
        return ObjectivePhase.BASELINE

    elif current_phase == ObjectivePhase.BREADTH:
        # Breadth: cover unprobed dimensions, especially critical ones
        # Move to deep_probe when: most critical dimensions are probed OR budget is tight
        critical_covered = unprobed_count <= max(1, stats["total"] // 3)
        budget_forces_advance = pressure in ("tight", "critical")

        if critical_covered or budget_forces_advance:
            if weak_count > 0 and allows_deep_probe:
                return ObjectivePhase.DEEP_PROBE
            elif allows_weakness_re_probe:
                return ObjectivePhase.WEAKNESS_RE_PROBE
            else:
                return ObjectivePhase.CLOSE
        return ObjectivePhase.BREADTH

    elif current_phase == ObjectivePhase.DEEP_PROBE:
        # Deep probe: investigate weak/uncertain dimensions thoroughly
        # Move to weakness_re_probe when weak dimensions have been probed at least once more
        # or budget forces advance
        weak_addressed = weak_count == 0 or all(
            cov.turns and len(cov.turns) >= 2
            for dim_id, cov in plan.coverage.items()
            if cov.status == CoverageStatus.PROBED_WEAK
        )
        budget_forces_advance = pressure in ("tight", "critical")

        if weak_addressed or budget_forces_advance:
            if allows_weakness_re_probe and weak_count > 0:
                return ObjectivePhase.WEAKNESS_RE_PROBE
            elif allows_stress_test and strong_count >= 2 and unprobed_count == 0:
                return ObjectivePhase.STRESS_TEST
            else:
                return ObjectivePhase.CLOSE
        return ObjectivePhase.DEEP_PROBE

    elif current_phase == ObjectivePhase.WEAKNESS_RE_PROBE:
        # Weakness re-probe: systematically re-probe weak dimensions
        # Move to stress_test or close
        budget_forces_advance = pressure in ("tight", "critical")
        weak_sufficiently_addressed = weak_count == 0 or all(
            cov.turns and len(cov.turns) >= 3
            for dim_id, cov in plan.coverage.items()
            if cov.status == CoverageStatus.PROBED_WEAK
        )

        if weak_sufficiently_addressed or budget_forces_advance:
            if allows_stress_test and strong_count >= 2 and unprobed_count == 0 and evidence_sufficient:
                return ObjectivePhase.STRESS_TEST
            else:
                return ObjectivePhase.CLOSE
        return ObjectivePhase.WEAKNESS_RE_PROBE

    elif current_phase == ObjectivePhase.STRESS_TEST:
        # Stress test: deep challenge on strong areas, edge cases
        # Only for complete/expert depth with sufficient evidence
        budget_forces_advance = pressure in ("tight", "critical")
        if budget_forces_advance or evidence_sufficient:
            return ObjectivePhase.CLOSE
        return ObjectivePhase.STRESS_TEST

    elif current_phase == ObjectivePhase.CLOSE:
        # Close: final synthesis, no new targets
        return ObjectivePhase.CLOSE

    # Default fallback
    return ObjectivePhase.BREADTH


def _apply_objective_phase_constraints(
    candidates: list[dict[str, Any]],
    plan: InterviewPlanState,
    budget: InterviewBudget | None,
    objective_phase: ObjectivePhase,
) -> list[dict[str, Any]]:
    """Apply objective-phase-specific constraints to candidate targets.

    This modifies candidate scores and availability based on the active objective phase.
    The close phase prevents ordinary new-target selection.
    """
    if not candidates:
        return candidates

    for c in candidates:
        dim_id = c["dimension_id"]
        cov = plan.coverage.get(dim_id)
        is_unprobed = cov is None or cov.status == CoverageStatus.UNPROBED
        is_weak = cov is not None and cov.status == CoverageStatus.PROBED_WEAK
        is_strong = cov is not None and cov.status == CoverageStatus.PROBED_STRONG
        is_emergent = c.get("origin") == "emergent"

        if objective_phase == ObjectivePhase.BASELINE:
            # Baseline: prioritize unprobed dimensions, especially high-priority
            if is_unprobed:
                c["priority_score"] *= 1.5
            # Deprioritize emergent and deep probing
            if is_emergent:
                c["priority_score"] *= 0.3
            if c.get("probing_hint") in ("deep", "challenge"):
                c["priority_score"] *= 0.5

        elif objective_phase == ObjectivePhase.BREADTH:
            # Breadth: prioritize unprobed, deprioritize deep on already-probed
            if is_unprobed:
                c["priority_score"] *= 1.3
            elif is_weak:
                c["priority_score"] *= 1.1
            # Penalize deep probing on adequate/strong
            if not is_unprobed and c.get("probing_hint") in ("deep", "challenge"):
                c["priority_score"] *= 0.7
            # Emergent targets allowed but lower priority
            if is_emergent:
                c["priority_score"] *= 0.8

        elif objective_phase == ObjectivePhase.DEEP_PROBE:
            # Deep probe: prioritize weak/uncertain, allow deep probing
            if is_weak:
                c["priority_score"] *= 1.5
                # Encourage deep probing for weak dimensions
                if c.get("probing_hint") in ("deep", "challenge", "deepen"):
                    c["priority_score"] *= 1.2
            elif is_unprobed:
                c["priority_score"] *= 0.8  # Still allow but lower priority
            # Emergent targets get normal weight
            if is_emergent:
                c["priority_score"] *= 1.0

        elif objective_phase == ObjectivePhase.WEAKNESS_RE_PROBE:
            # Weakness re-probe: focus ONLY on weak dimensions
            if is_weak:
                c["priority_score"] *= 2.0
                if c.get("probing_hint") in ("deep", "challenge", "deepen"):
                    c["priority_score"] *= 1.3
            else:
                # Heavily penalize non-weak targets
                c["priority_score"] *= 0.2
            # No emergent exploration in this phase
            if is_emergent:
                c["priority_score"] *= 0.1

        elif objective_phase == ObjectivePhase.STRESS_TEST:
            # Stress test: challenge strong areas, explore edge cases
            if is_strong:
                c["priority_score"] *= 1.5
                if c.get("probing_hint") in ("challenge", "deep"):
                    c["priority_score"] *= 1.3
            elif is_weak:
                c["priority_score"] *= 1.0  # Still address weaknesses
            else:
                c["priority_score"] *= 0.5
            # Emergent targets allowed for edge cases
            if is_emergent:
                c["priority_score"] *= 1.1

        elif objective_phase == ObjectivePhase.CLOSE:
            # Close: ONLY contradictions and urgent gaps allowed
            # All normal targets heavily penalized
            is_contradiction = c.get("reason", "").startswith("Unresolved contradiction")
            is_urgent_gap = c.get("reason", "").startswith("High-priority candidate gap")

            if not (is_contradiction or is_urgent_gap):
                c["priority_score"] *= 0.05  # Effectively eliminate
            else:
                c["priority_score"] *= 1.0  # Allow contradictions/urgent gaps

            # No emergent targets
            if is_emergent:
                c["priority_score"] *= 0.05

    # Re-sort after applying phase constraints
    candidates.sort(key=lambda c: c["priority_score"], reverse=True)
    return candidates


def _get_probing_policy_for_phase(
    objective_phase: ObjectivePhase,
    depth: str,
    budget_pressure: str,
    candidate_probing_hint: str,
) -> ProbingPolicy:
    """Get the probing policy for the current objective phase and depth.

    This is the single source of truth for probing policy by phase/depth/pressure.
    Budget pressure is the FINAL authority - it overrides phase and depth settings.
    Depth constraints are also final - candidate hints cannot override depth caps.
    """
    # Base policy from phase
    base_policy = ProbingPolicy()

    if objective_phase == ObjectivePhase.BASELINE:
        base_policy = ProbingPolicy(depth="surface", max_follow_ups=0, pressure_level="low")

    elif objective_phase == ObjectivePhase.BREADTH:
        base_policy = ProbingPolicy(depth="standard", max_follow_ups=1, pressure_level="low")

    elif objective_phase == ObjectivePhase.DEEP_PROBE:
        base_policy = ProbingPolicy(depth="deep", max_follow_ups=2, pressure_level="medium")

    elif objective_phase == ObjectivePhase.WEAKNESS_RE_PROBE or objective_phase == ObjectivePhase.STRESS_TEST:
        base_policy = ProbingPolicy(depth="deep", max_follow_ups=2, pressure_level="high")

    elif objective_phase == ObjectivePhase.CLOSE:
        base_policy = ProbingPolicy(depth="surface", max_follow_ups=0, pressure_level="low")

    # Track if depth was capped by depth constraints (for candidate hint checks)
    depth_capped_by_depth = False

    # Depth-specific adjustments (these are constraints, not upgrades)
    if depth == "short":
        # Short: limit everything
        if base_policy.depth == "deep":
            base_policy.depth = "standard"
            depth_capped_by_depth = True
        base_policy.max_follow_ups = min(base_policy.max_follow_ups, 1)
        if objective_phase in (ObjectivePhase.WEAKNESS_RE_PROBE, ObjectivePhase.STRESS_TEST):
            # Short depth doesn't do these phases
            base_policy.depth = "standard"
            depth_capped_by_depth = True
            base_policy.max_follow_ups = 1

    elif depth == "medium":
        # Medium: standard limits
        if objective_phase == ObjectivePhase.STRESS_TEST:
            # Medium doesn't do stress test
            base_policy.depth = "standard"
            depth_capped_by_depth = True
            base_policy.max_follow_ups = 1

    # Candidate hint can upgrade within phase/depth limits (but not override depth caps)
    if candidate_probing_hint == "challenge" and base_policy.pressure_level != "high":
        base_policy.pressure_level = "high"
    elif candidate_probing_hint == "deep" and base_policy.depth != "deep" and not depth_capped_by_depth:
        # Only upgrade if phase allows deep AND depth wasn't capped by depth constraint
        if objective_phase in (ObjectivePhase.DEEP_PROBE, ObjectivePhase.WEAKNESS_RE_PROBE, ObjectivePhase.STRESS_TEST):
            base_policy.depth = "deep"

    # Budget pressure adjustments (FINAL AUTHORITY - overrides everything above)
    if budget_pressure == "tight":
        base_policy.depth = "surface"
        base_policy.max_follow_ups = 0
        base_policy.pressure_level = "low"
    elif budget_pressure == "moderate":
        if base_policy.depth == "deep":
            base_policy.depth = "standard"
        base_policy.max_follow_ups = min(base_policy.max_follow_ups, 1)
    elif budget_pressure == "critical":
        base_policy.depth = "surface"
        base_policy.max_follow_ups = 0
        base_policy.pressure_level = "low"

    return base_policy


def _build_decision_from_candidate(
    candidate: dict[str, Any],
    *,
    plan: InterviewPlanState,
    analysis: TurnAnalysis,
    model: str,
    budget: InterviewBudget | None = None,
    objective_phase: ObjectivePhase = ObjectivePhase.BREADTH,
) -> PlannerDecision:
    """Build a PlannerDecision from a deterministic candidate selection.

    Uses the objective phase to determine probing policy, respecting
    depth, budget pressure, and phase-specific constraints.
    """
    probing_hint = candidate.get("probing_hint", "standard")

    # Get probing policy from objective phase (single source of truth)
    depth = budget.depth if budget else "medium"
    budget_pressure = _classify_budget_pressure(budget) if budget else "ample"
    policy = _get_probing_policy_for_phase(
        objective_phase=objective_phase,
        depth=depth,
        budget_pressure=budget_pressure,
        candidate_probing_hint=probing_hint,
    )

    # Desired depth from objective phase and budget
    desired_depth = policy.depth

    # Budget impact classification
    budget_impact: Literal["low", "medium", "high"] = "low"
    if budget is not None:
        pressure = _classify_budget_pressure(budget)
        if pressure == "critical":
            budget_impact = "high"
        elif pressure == "tight" or probing_hint in ("deep", "challenge"):
            budget_impact = "medium"

    origin_val: Literal["planned", "emergent"] = candidate.get("origin", "planned")

    # Estimated turns needed based on phase policy
    est_turns = 1
    if budget is not None:
        pressure = _classify_budget_pressure(budget)
        if pressure == "tight":
            est_turns = 1
        elif pressure == "moderate":
            est_turns = min(policy.max_follow_ups + 1, 2)
        elif pressure == "ample":
            est_turns = min(policy.max_follow_ups + 1, 3)

    return PlannerDecision(
        target_dimension=candidate["dimension_id"],
        objective=candidate["reason"],
        rationale=candidate["reason"],
        origin=origin_val,
        triggered_by_turn=analysis.turn_index if candidate.get("origin") == "emergent" else None,
        triggered_by_signal=candidate["reason"] if candidate.get("origin") == "emergent" else None,
        desired_depth=desired_depth,
        probing_policy=policy,
        estimated_turns_needed=est_turns,
        budget_impact=budget_impact,
        planner_model=model,
        planner_prompt_version=1,
        decided_at=datetime.now(UTC).isoformat(),
    )


# ---------------------------------------------------------------------------
# LLM disambiguation for competing targets
# ---------------------------------------------------------------------------


async def _llm_disambiguate(
    provider: LLMProvider,
    candidates: list[dict[str, Any]],
    *,
    input_data: PlannerDecisionInput,
    plan: InterviewPlanState,
    analysis: TurnAnalysis,
    model: str,
    budget: InterviewBudget | None = None,
    session_id: str,
    objective_phase: ObjectivePhase = ObjectivePhase.BREADTH,
) -> PlannerDecision:
    """Use LLM to disambiguate among competing valid investigation targets."""
    prompt_tmpl = load_prompt("planner_decision")

    # Format candidates for prompt
    candidates_text = "\n".join(
        f"- {c['dimension_id']}: {c['reason']} (priority={c['priority_score']:.1f}, "
        f"probing={c['probing_hint']})"
        for c in candidates
    )

    # Format coverage state
    coverage_lines = []
    for dim_id, cov in plan.coverage.items():
        status = cov.status.value if hasattr(cov.status, "value") else str(cov.status)
        coverage_lines.append(f"- {dim_id}: {status}")
    coverage_text = "\n".join(coverage_lines) if coverage_lines else "No coverage tracked."

    # Format rolling summary
    rolling_summary = plan.rolling_summary or "No prior context."

    prompt_str = prompt_tmpl.render(
        untrusted_data_rule=UNTRUSTED_DATA_RULE,
        role=input_data.role,
        mode=input_data.mode,
        current_turn=str(input_data.current_turn_index),
        coverage_state=coverage_text,
        rolling_summary=rolling_summary,
        candidates_text=candidates_text,
        turn_quality=analysis.overall_turn_quality,
    )

    token = active_session_id.set(session_id) if session_id else None

    try:
        res = await instrumented_call(
            provider,
            prompt_tmpl.name,
            prompt_tmpl.version,
            [Message(role="user", content=prompt_str)],
            temperature=prompt_tmpl.temperature or 0.0,
            json_schema=_PlannerLLMOutput,
        )

        raw = _PlannerLLMOutput.model_validate_json(res.text)

        # Validate that the chosen dimension exists in candidates
        valid_dims = {c["dimension_id"] for c in candidates}
        if raw.target_dimension not in valid_dims:
            logger.warning(
                "Planner LLM chose dimension %r not in candidates %s; using deterministic top.",
                raw.target_dimension,
                valid_dims,
            )
            return _build_decision_from_candidate(
                candidates[0], plan=plan, analysis=analysis, model=model,
                budget=budget, objective_phase=objective_phase,
            )

        # Find the matching candidate for origin/probing info
        matched = next(
            (c for c in candidates if c["dimension_id"] == raw.target_dimension),
            candidates[0],
        )

        # Build probing policy from LLM output, then constrain by objective phase
        depth = budget.depth if budget else "medium"
        budget_pressure = _classify_budget_pressure(budget) if budget else "ample"
        candidate_hint = matched.get("probing_hint", "standard")
        
        # Get base policy from objective phase (single source of truth)
        phase_policy = _get_probing_policy_for_phase(
            objective_phase=objective_phase,
            depth=depth,
            budget_pressure=budget_pressure,
            candidate_probing_hint=candidate_hint,
        )
        
        # Merge LLM preferences with phase policy
        policy_dict = (
            raw.probing_policy.model_dump()
            if hasattr(raw.probing_policy, "model_dump")
            else (raw.probing_policy or {})
        )
        probing_policy = ProbingPolicy(
            depth=policy_dict.get("depth", phase_policy.depth),
            max_follow_ups=min(policy_dict.get("max_follow_ups", phase_policy.max_follow_ups), phase_policy.max_follow_ups),
            require_evidence=policy_dict.get("require_evidence", True),
            allow_hypothetical=policy_dict.get("allow_hypothetical", True),
            pressure_level=policy_dict.get("pressure_level", phase_policy.pressure_level),
        )
        
        # Ensure we don't exceed phase policy limits
        if probing_policy.depth == "deep" and phase_policy.depth != "deep":
            probing_policy.depth = phase_policy.depth
        if probing_policy.max_follow_ups > phase_policy.max_follow_ups:
            probing_policy.max_follow_ups = phase_policy.max_follow_ups

        # Determine desired depth from phase policy
        desired_depth = phase_policy.depth

        origin_val: Literal["planned", "emergent"] = matched.get("origin", "planned")
        budget_val: Literal["low", "medium", "high"] = raw.budget_impact  # type: ignore[assignment]

        return PlannerDecision(
            target_dimension=raw.target_dimension,
            objective=raw.objective,
            rationale=raw.rationale,
            origin=origin_val,
            triggered_by_turn=(
                analysis.turn_index if matched.get("origin") == "emergent" else None
            ),
            triggered_by_signal=(
                matched["reason"] if matched.get("origin") == "emergent" else None
            ),
            desired_depth=desired_depth,
            probing_policy=probing_policy,
            estimated_turns_needed=raw.estimated_turns_needed,
            budget_impact=budget_val,
            planner_model=model,
            planner_prompt_version=prompt_tmpl.version,
            decided_at=datetime.now(UTC).isoformat(),
        )

    except (ValidationError, json.JSONDecodeError) as parse_err:
        logger.warning(
            "Planner LLM JSON parse failed, attempting repair: %s", parse_err
        )
        # Attempt one repair call
        try:
            repair_res = await instrumented_call(
                provider,
                f"{prompt_tmpl.name}_repair",
                prompt_tmpl.version,
                [
                    Message(role="user", content=prompt_str),
                    Message(role="assistant", content=res.text),
                    Message(
                        role="user",
                        content=(
                            "The output was not valid JSON matching the schema. "
                            "Please output strictly valid JSON matching the requested schema."
                        ),
                    ),
                ],
                temperature=0.0,
                json_schema=_PlannerLLMOutput,
            )
            raw = _PlannerLLMOutput.model_validate_json(repair_res.text)

            # Same validation as above
            valid_dims = {c["dimension_id"] for c in candidates}
            if raw.target_dimension not in valid_dims:
                return _build_decision_from_candidate(
                    candidates[0], plan=plan, analysis=analysis, model=model,
                    budget=budget, objective_phase=objective_phase,
                )

            matched = next(
                (c for c in candidates if c["dimension_id"] == raw.target_dimension),
                candidates[0],
            )
            
            # Get phase policy for repair path
            depth = budget.depth if budget else "medium"
            budget_pressure = _classify_budget_pressure(budget) if budget else "ample"
            candidate_hint = matched.get("probing_hint", "standard")
            phase_policy = _get_probing_policy_for_phase(
                objective_phase=objective_phase,
                depth=depth,
                budget_pressure=budget_pressure,
                candidate_probing_hint=candidate_hint,
            )
            
            policy_dict = (
                raw.probing_policy.model_dump()
                if hasattr(raw.probing_policy, "model_dump")
                else (raw.probing_policy or {})
            )
            probing_policy = ProbingPolicy(
                depth=policy_dict.get("depth", phase_policy.depth),
                max_follow_ups=min(policy_dict.get("max_follow_ups", phase_policy.max_follow_ups), phase_policy.max_follow_ups),
                require_evidence=policy_dict.get("require_evidence", True),
                allow_hypothetical=policy_dict.get("allow_hypothetical", True),
                pressure_level=policy_dict.get("pressure_level", phase_policy.pressure_level),
            )
            
            if probing_policy.depth == "deep" and phase_policy.depth != "deep":
                probing_policy.depth = phase_policy.depth
            if probing_policy.max_follow_ups > phase_policy.max_follow_ups:
                probing_policy.max_follow_ups = phase_policy.max_follow_ups

            origin_val_r: Literal["planned", "emergent"] = matched.get("origin", "planned")
            budget_val_r: Literal["low", "medium", "high"] = raw.budget_impact  # type: ignore[assignment]
            desired_depth_r = phase_policy.depth

            return PlannerDecision(
                target_dimension=raw.target_dimension,
                objective=raw.objective,
                rationale=raw.rationale,
                origin=origin_val_r,
                desired_depth=desired_depth_r,
                probing_policy=probing_policy,
                estimated_turns_needed=raw.estimated_turns_needed,
                budget_impact=budget_val_r,
                planner_model=model,
                planner_prompt_version=prompt_tmpl.version,
                decided_at=datetime.now(UTC).isoformat(),
            )
        except Exception as repair_err:
            logger.error(
                "Planner repair failed: %s. Using deterministic fallback.",
                repair_err,
            )
            return _build_decision_from_candidate(
                candidates[0], plan=plan, analysis=analysis, model=model,
                budget=budget, objective_phase=objective_phase,
            )

    except Exception as call_err:
        logger.error("Planner LLM call failed: %s. Using deterministic fallback.", call_err)
        return _build_decision_from_candidate(
            candidates[0], plan=plan, analysis=analysis, model=model,
            budget=budget, objective_phase=objective_phase,
        )

    finally:
        if token is not None:
            active_session_id.reset(token)
