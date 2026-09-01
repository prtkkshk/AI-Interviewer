"""Dynamic interviewer generation with critic validation and bounded fallback.

Replaces v1's fixed ladder-to-prompt-file mapping with free-text generation grounded in
retrieved corpus chunks, bounded transcript history, and InterviewPlanState coverage.

Phase 3.0.2: owns generation only. Regeneration loop moved to TurnController.
`generate_question()` — single generation, no critic, no retry, no fallback.
`generate_next_turn_with_critic()` — preserved for V1 compatibility.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.ai.coverage_decision import select_next_coverage_target
from app.ai.critic import run_critic_pass
from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, active_session_id, instrumented_call
from app.ai.sanitize import UNTRUSTED_DATA_RULE, wrap_untrusted
from app.schemas.corpus import CorpusQueryResult
from app.schemas.critic import CriticEvent, CriticResult, DynamicGenerationOutput
from app.schemas.interview_plan import CoverageStatus, InterviewPlanState
from app.schemas.planner_decision import PlannerDecision
from app.services.dedup_service import check_question_duplicate
from app.services.fallback_bank import get_fallback_question
from app.services.summary_service import get_bounded_generation_context

logger = logging.getLogger(__name__)

# Global in-memory log of critic events for harness inspection and metric reporting
CRITIC_EVENT_LOG: list[CriticEvent] = []


def get_critic_events() -> list[CriticEvent]:
    return list(CRITIC_EVENT_LOG)


def clear_critic_events() -> None:
    CRITIC_EVENT_LOG.clear()


def calculate_critic_metrics() -> dict[str, Any]:
    total = len(CRITIC_EVENT_LOG)
    if total == 0:
        return {"total_events": 0, "pass_rate": 1.0, "regenerate_rate": 0.0, "fallback_rate": 0.0}
    passes = sum(1 for e in CRITIC_EVENT_LOG if e.verdict == "pass")
    regenerates = sum(1 for e in CRITIC_EVENT_LOG if e.verdict == "regenerate")
    fallbacks = sum(1 for e in CRITIC_EVENT_LOG if e.verdict == "fallback")
    return {
        "total_events": total,
        "pass_count": passes,
        "regenerate_count": regenerates,
        "fallback_count": fallbacks,
        "pass_rate": passes / total,
        "regenerate_rate": regenerates / total,
        "fallback_rate": fallbacks / total,
    }


def _get_target_dimensions_str(
    plan: InterviewPlanState,
    decision: PlannerDecision | None = None,
) -> str:
    """Get target dimensions string, preferring planner decision when available."""
    if decision is not None:
        # PlannerDecision provides the authoritative investigation target
        policy_hint = decision.probing_policy
        return (
            f"PRIMARY TARGET: {decision.target_dimension} "
            f"(objective: {decision.objective})\n"
            f"Probing policy: depth={policy_hint.depth}, "
            f"pressure={policy_hint.pressure_level}, "
            f"require_evidence={policy_hint.require_evidence}, "
            f"allow_hypothetical={policy_hint.allow_hypothetical}"
        )
    weak = [dim for dim, cov in plan.coverage.items() if cov.status == CoverageStatus.PROBED_WEAK]
    unprobed = [dim for dim, cov in plan.coverage.items() if cov.status == CoverageStatus.UNPROBED]
    adequate = [
        dim for dim, cov in plan.coverage.items() if cov.status == CoverageStatus.PROBED_ADEQUATE
    ]
    ordered = weak + unprobed + adequate
    if not ordered:
        return "All core dimensions have been probed. Probe deeper tradeoffs or prepare for session close."

    next_target = select_next_coverage_target(plan)
    lead = (
        f"NEXT DIMENSION TO ADVANCE (mandatory this turn): {next_target}\n"
        if next_target
        else ""
    )
    return f"{lead}Other dimensions still needing coverage: {', '.join(ordered[:6])}"


def _get_planner_directed_context(decision: PlannerDecision | None) -> str:
    """Build the Planner-Directed Investigation context block for the prompt.

    This is the authoritative WHAT from the planner that the interviewer (HOW) must follow.
    """
    if decision is None:
        return (
            "No planner override for this turn. You MUST advance coverage: build the "
            "next question around the 'NEXT DIMENSION TO ADVANCE' named in "
            "'Target Dimensions Needing Coverage' above, bridging naturally from the "
            "candidate's last answer. Do not keep re-probing dimensions already covered."
        )

    policy = decision.probing_policy
    return (
        f"Planner-Directed Investigation Target:\n"
        f"  Target Dimension: {decision.target_dimension}\n"
        f"  Objective: {decision.objective}\n"
        f"  Desired Depth: {decision.desired_depth}\n"
        f"  Probing Depth: {policy.depth}\n"
        f"  Max Follow-ups: {policy.max_follow_ups}\n"
        f"  Pressure Level: {policy.pressure_level}\n"
        f"  Require Evidence: {policy.require_evidence}\n"
        f"  Allow Hypothetical: {policy.allow_hypothetical}\n"
        f"  Estimated Turns Needed: {decision.estimated_turns_needed}\n"
        f"  Budget Impact: {decision.budget_impact}\n"
        f"  Origin: {decision.origin}\n"
        f"The generated question MUST investigate this target dimension and objective. "
        f"Do not change the investigation target or investigate a different dimension."
    )


def _format_recent_turns(turns: list[Any]) -> str:
    if not turns:
        return "None yet (opening turn of the session)."
    lines: list[str] = []
    for t in turns:
        idx = (
            getattr(t, "index", None)
            if hasattr(t, "index")
            else (t.get("index") if isinstance(t, dict) else "?")
        )
        q = (
            getattr(t, "question_text", "")
            if hasattr(t, "question_text")
            else (t.get("question_text", "") if isinstance(t, dict) else "")
        )
        a = (
            getattr(t, "answer_text", "")
            if hasattr(t, "answer_text")
            else (t.get("answer_text", "") if isinstance(t, dict) else "")
        )
        lines.append(f"Turn {idx} Interviewer: {q}")
        if a:
            lines.append(f"Turn {idx} Candidate: {a}")
    return "\n".join(lines)


def _format_corpus_guidance(retrieved_chunks: list[CorpusQueryResult]) -> str:
    if not retrieved_chunks:
        return "No specific corpus chunks retrieved for this turn."
    lines: list[str] = []
    for r in retrieved_chunks:
        c = r.chunk
        type_val = c.type.value if hasattr(c.type, "value") else str(c.type)
        lines.append(f"[{type_val.upper()}: {c.title}] {c.text}")
    return "\n".join(lines)


async def generate_question(
    provider: LLMProvider,
    plan: InterviewPlanState,
    role: str,
    mode: str,
    candidate_profile: dict[str, Any] | None,
    turns: list[Any],
    retrieved_chunks: list[CorpusQueryResult],
    last_candidate_answer: str,
    session_id: str | None = None,
    planner_decision: PlannerDecision | None = None,
    regeneration_context: str = "",
) -> DynamicGenerationOutput:
    """Generate ONE question from the PlannerDecision.

    Phase 3.0.2: Narrow generation contract for TurnController orchestration.
    No critic call, no retry loop, no fallback selection.
    Regeneration context from a previous rejection is passed via `regeneration_context`.
    """
    prompt_tmpl = load_prompt("interviewer_dynamic")

    bounded_summary, recent_turns = get_bounded_generation_context(turns, plan.rolling_summary)
    recent_turns_str = _format_recent_turns(recent_turns)
    corpus_str = _format_corpus_guidance(retrieved_chunks)
    target_dims_str = _get_target_dimensions_str(plan, planner_decision)
    planner_directed_context = _get_planner_directed_context(planner_decision)

    profile_context = ""
    if candidate_profile:
        profile_context = f"Candidate Profile Claims:\n{json.dumps(candidate_profile, indent=2)}\n"

    token = active_session_id.set(session_id) if session_id else None

    try:
        prompt_str = prompt_tmpl.render(
            role_label=role.replace("_", " ").title(),
            mode_label=mode.replace("_", " ").title(),
            untrusted_data_rule=UNTRUSTED_DATA_RULE,
            profile_context=profile_context,
            rolling_summary=bounded_summary or "None yet.",
            recent_turns_block=recent_turns_str,
            corpus_guidance=corpus_str,
            target_dimensions=target_dims_str,
            difficulty_level=str(plan.difficulty_level),
            turns_remaining=str(plan.turns_remaining_target),
            candidate_answer_block=wrap_untrusted(
                last_candidate_answer or "None (opening turn)", source="candidate_answer"
            ),
            critic_retry_section=regeneration_context,
            planner_directed_context=planner_directed_context,
            probing_depth=planner_decision.probing_policy.depth if planner_decision else "standard",
            max_follow_ups=str(planner_decision.probing_policy.max_follow_ups) if planner_decision else "1",
            pressure_level=planner_decision.probing_policy.pressure_level if planner_decision else "medium",
            require_evidence=str(planner_decision.probing_policy.require_evidence).lower() if planner_decision else "true",
            allow_hypothetical=str(planner_decision.probing_policy.allow_hypothetical).lower() if planner_decision else "true",
            desired_depth=planner_decision.desired_depth if planner_decision else "standard",
        )

        res = await instrumented_call(
            provider,
            "interviewer_dynamic",
            prompt_tmpl.version,
            [Message(role="user", content=prompt_str)],
            temperature=prompt_tmpl.temperature or 0.7,
            json_schema=DynamicGenerationOutput,
        )

        try:
            gen_output = DynamicGenerationOutput.model_validate_json(res.text)
        except Exception as parse_err:
            logger.warning(
                "Dynamic interviewer JSON parse error: %s. Using text.",
                parse_err,
            )
            gen_output = DynamicGenerationOutput(
                question_text=res.text.strip().strip('"'),
                move="follow_up",
                targets_dimension="general",
                rationale="Direct model output.",
            )

        return gen_output
    finally:
        if token is not None:
            active_session_id.reset(token)


def _extract_asked_questions(turns: list[Any]) -> list[str]:
    """Extract asked question texts from turn records."""
    asked = [
        getattr(t, "question_text", "")
        if hasattr(t, "question_text")
        else (t.get("question_text", "") if isinstance(t, dict) else "")
        for t in turns
    ]
    return [q for q in asked if q]


# Regeneration context template — used by TurnController V2 loop.
# Kept as a constant to avoid inline prompt text in services.
REGENERATION_CONTEXT_TEMPLATE = (
    "# Previous Attempt Rejected by Critic\n"
    "Your previous question: '{question_text}' was rejected.\n"
    "Critic Objection: {objection}\n"
    "Instruction: Generate a fresh, distinct question addressing this "
    "objection while maintaining connection to the candidate's last answer. "
    "Pivot to a completely new inquiry angle and ensure the question stays strictly within the target difficulty level.\n"
)


async def generate_next_turn_with_critic(
    provider: LLMProvider,
    plan: InterviewPlanState,
    role: str,
    mode: str,
    candidate_profile: dict[str, Any] | None,
    turns: list[Any],
    retrieved_chunks: list[CorpusQueryResult],
    last_candidate_answer: str,
    hidden_root_cause: str | None = None,
    session_id: str | None = None,
    max_retries: int = 2,
    planner_decision: PlannerDecision | None = None,
) -> DynamicGenerationOutput:
    """V1-compatible generation loop with critic validation and bounded fallback.

    Preserved for V1 callers (session_service.py). V2 callers (TurnController) should use
    `generate_question()` + `run_critic_pass()` in an orchestration loop.
    """
    prompt_tmpl = load_prompt("interviewer_dynamic")

    bounded_summary, recent_turns = get_bounded_generation_context(turns, plan.rolling_summary)
    recent_turns_str = _format_recent_turns(recent_turns)
    corpus_str = _format_corpus_guidance(retrieved_chunks)
    target_dims_str = _get_target_dimensions_str(plan, planner_decision)
    planner_directed_context = _get_planner_directed_context(planner_decision)

    profile_context = ""
    if candidate_profile:
        profile_context = f"Candidate Profile Claims:\n{json.dumps(candidate_profile, indent=2)}\n"

    asked_questions = _extract_asked_questions(turns)

    # Rehydrate fingerprints from turns
    existing_fps = {fp.turn_index for fp in plan.asked_fingerprints}
    for t in turns:
        t_idx = (
            getattr(t, "index", None)
            if hasattr(t, "index")
            else (t.get("index") if isinstance(t, dict) else None)
        )
        t_q = (
            getattr(t, "question_text", "")
            if hasattr(t, "question_text")
            else (t.get("question_text", "") if isinstance(t, dict) else "")
        )
        if t_q and t_idx not in existing_fps:
            from app.schemas.interview_plan import QuestionFingerprint

            plan.asked_fingerprints.append(
                QuestionFingerprint(turn_index=t_idx or 0, question_text=t_q)
            )

    critic_retry_section = ""
    current_turn_index = len(turns) + 1
    token = active_session_id.set(session_id) if session_id else None

    try:
        for attempt in range(1, max_retries + 2):  # 1 initial + max_retries
            prompt_str = prompt_tmpl.render(
                role_label=role.replace("_", " ").title(),
                mode_label=mode.replace("_", " ").title(),
                untrusted_data_rule=UNTRUSTED_DATA_RULE,
                profile_context=profile_context,
                rolling_summary=bounded_summary or "None yet.",
                recent_turns_block=recent_turns_str,
                corpus_guidance=corpus_str,
                target_dimensions=target_dims_str,
                difficulty_level=str(plan.difficulty_level),
                turns_remaining=str(plan.turns_remaining_target),
                candidate_answer_block=wrap_untrusted(
                    last_candidate_answer or "None (opening turn)", source="candidate_answer"
                ),
                critic_retry_section=critic_retry_section,
                planner_directed_context=planner_directed_context,
                probing_depth=planner_decision.probing_policy.depth if planner_decision else "standard",
                max_follow_ups=str(planner_decision.probing_policy.max_follow_ups) if planner_decision else "1",
                pressure_level=planner_decision.probing_policy.pressure_level if planner_decision else "medium",
                require_evidence=str(planner_decision.probing_policy.require_evidence).lower() if planner_decision else "true",
                allow_hypothetical=str(planner_decision.probing_policy.allow_hypothetical).lower() if planner_decision else "true",
                desired_depth=planner_decision.desired_depth if planner_decision else "standard",
            )

            # Call generator
            res = await instrumented_call(
                provider,
                "interviewer_dynamic",
                prompt_tmpl.version,
                [Message(role="user", content=prompt_str)],
                temperature=prompt_tmpl.temperature or 0.7,
                json_schema=DynamicGenerationOutput,
            )

            try:
                gen_output = DynamicGenerationOutput.model_validate_json(res.text)
            except Exception as parse_err:
                logger.warning(
                    "Dynamic interviewer JSON parse error on attempt %d: %s. Using text.",
                    attempt,
                    parse_err,
                )
                gen_output = DynamicGenerationOutput(
                    question_text=res.text.strip().strip('"'),
                    move="follow_up",
                    targets_dimension="general",
                    rationale="Direct model output.",
                )

            proposed_q = gen_output.question_text.strip()

            # 1. Check embedding dedup against prior session fingerprints
            is_dup, dup_score, matched_fp = await check_question_duplicate(
                proposed_q, plan.asked_fingerprints, provider
            )
            if is_dup and matched_fp:
                critic_res = CriticResult(
                    on_topic=True,
                    repeats_prior_question=True,
                    leaks_hidden_scenario_info=False,
                    appropriate_difficulty=True,
                    demeaning_or_unfair=False,
                    objection=f"Question is a duplicate of turn {matched_fp.turn_index}: '{matched_fp.question_text[:50]}...'",
                    verdict="regenerate",
                )
            else:
                # 2. Run Critic Pass
                critic_res = await run_critic_pass(
                    provider=provider,
                    proposed_question=proposed_q,
                    plan=plan,
                    role=role,
                    mode=mode,
                    asked_questions=asked_questions,
                    hidden_root_cause=hidden_root_cause,
                    session_id=session_id,
                    planner_decision=planner_decision,
                )

            # Record event
            event = CriticEvent(
                session_id=session_id,
                turn_index=current_turn_index,
                attempt=attempt,
                verdict=critic_res.verdict,
                objection=critic_res.objection,
                proposed_question=proposed_q,
                move=gen_output.move,
                targets_dimension=gen_output.targets_dimension,
            )
            CRITIC_EVENT_LOG.append(event)

            if critic_res.verdict == "pass":
                logger.info(
                    "Critic PASSED turn %d (attempt %d): '%s'",
                    current_turn_index,
                    attempt,
                    proposed_q[:60],
                )
                return gen_output

            # Critic failed -> set up retry instruction
            logger.warning(
                "Critic REJECTED turn %d attempt %d/%d: %s",
                current_turn_index,
                attempt,
                max_retries + 1,
                critic_res.objection,
            )
            critic_retry_section = REGENERATION_CONTEXT_TEMPLATE.format(
                question_text=proposed_q,
                objection=critic_res.objection,
            )

        # If loop exhausts all retries -> Fallback
        target_dim = (
            weak[0]
            if (
                weak := [
                    d for d, c in plan.coverage.items() if c.status == CoverageStatus.PROBED_WEAK
                ]
            )
            else None
        )
        fallback_q = get_fallback_question(role, mode, target_dim, asked_questions)

        fallback_event = CriticEvent(
            session_id=session_id,
            turn_index=current_turn_index,
            attempt=max_retries + 1,
            verdict="fallback",
            objection="Max regenerate retries exceeded without critic pass.",
            proposed_question=fallback_q,
            move="fallback",
            targets_dimension=target_dim or "general",
        )
        CRITIC_EVENT_LOG.append(fallback_event)
        logger.warning(
            "Dynamic generation fallback activated for turn %d: '%s'",
            current_turn_index,
            fallback_q[:60],
        )

        return DynamicGenerationOutput(
            question_text=fallback_q,
            move="fallback",
            targets_dimension=target_dim or "general",
            rationale="Fallback from pre-authored seed bank due to critic retry exhaustion.",
        )
    finally:
        if token is not None:
            active_session_id.reset(token)
