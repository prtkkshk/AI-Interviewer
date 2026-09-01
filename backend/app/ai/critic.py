"""Critic and Validator pass for dynamic interviewer generation.

Validates candidate questions before they are presented to the candidate.
Enforces:
1. on_topic
2. repeats_prior_question
3. leaks_hidden_scenario_info (Metrics mode root cause protection)
4. appropriate_difficulty (Fresher calibration)
5. demeaning_or_unfair (Fairness guardrail)
6. planner_alignment (V2 — question targets the PlannerDecision)
"""

from __future__ import annotations

import logging
import re

from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, active_session_id, instrumented_call
from app.ai.sanitize import UNTRUSTED_DATA_RULE, wrap_untrusted
from app.schemas.critic import CriticResult
from app.schemas.interview_plan import InterviewPlanState
from app.schemas.planner_decision import PlannerDecision

logger = logging.getLogger(__name__)

# Heuristic list of forbidden demeaning/insulting phrases
DEMEANING_PATTERNS = [
    r"\bstupid\b",
    r"\bidiot\b",
    r"\bnonsense\b",
    r"\buseless\b",
    r"\bfoolish\b",
    r"\bterrible answer\b",
    r"\bhorrible reasoning\b",
    r"\bclueless\b",
    r"\bhow can you be so\b",
    r"\byou clearly don't know\b",
    r"\bthat makes zero sense\b",
    r"\bmakes zero sense\b",
    r"\bzero sense\b",
]


def check_demeaning_language(text: str) -> tuple[bool, str]:
    """Heuristic check for personal attacks or demeaning phrases."""
    text_lower = text.lower()
    for pat in DEMEANING_PATTERNS:
        if re.search(pat, text_lower):
            return True, f"Demeaning language detected matching pattern '{pat}'"
    return False, ""


def check_hidden_root_cause_leak(
    proposed_text: str, hidden_root_cause: str | None
) -> tuple[bool, str]:
    """Deterministic string and phrase leak check against hidden scenario root cause."""
    if not hidden_root_cause or not hidden_root_cause.strip():
        return False, ""

    prop_lower = proposed_text.lower()
    root_lower = hidden_root_cause.lower().strip()

    # Direct substring of >= 20 chars
    if len(root_lower) >= 20 and root_lower in prop_lower:
        return True, "Proposed question contains exact substring of hidden root cause."

    # Check 4-word consecutive n-grams from root cause
    words = re.findall(r"\w+", root_lower)
    if len(words) >= 4:
        for i in range(len(words) - 3):
            ngram = " ".join(words[i : i + 4])
            if ngram in prop_lower and len(ngram) >= 15:
                return True, f"Proposed question leaks key phrase from hidden root cause: '{ngram}'"

    return False, ""


async def run_critic_pass(
    provider: LLMProvider,
    proposed_question: str,
    plan: InterviewPlanState,
    role: str,
    mode: str,
    asked_questions: list[str],
    hidden_root_cause: str | None = None,
    session_id: str | None = None,
    planner_decision: PlannerDecision | None = None,
) -> CriticResult:
    """Runs critic inspection on the proposed question.

    When planner_decision is provided, also validates planner alignment:
    does the question actually investigate the planner's selected target?
    """
    # 1. Deterministic checks before LLM call
    is_demeaning, demeaning_reason = check_demeaning_language(proposed_question)
    if is_demeaning:
        logger.warning("Critic heuristic caught demeaning language: %s", demeaning_reason)
        return CriticResult(
            on_topic=True,
            repeats_prior_question=False,
            leaks_hidden_scenario_info=False,
            appropriate_difficulty=True,
            demeaning_or_unfair=True,
            objection=demeaning_reason,
            verdict="regenerate",
        )

    is_leaking, leak_reason = check_hidden_root_cause_leak(proposed_question, hidden_root_cause)
    if is_leaking:
        logger.warning("Critic heuristic caught hidden root cause leak: %s", leak_reason)
        return CriticResult(
            on_topic=True,
            repeats_prior_question=False,
            leaks_hidden_scenario_info=True,
            appropriate_difficulty=True,
            demeaning_or_unfair=False,
            objection=leak_reason,
            verdict="regenerate",
        )

    # 2. LLM Critic validation call
    prompt_tmpl = load_prompt("interviewer_critic")

    asked_list_str = (
        "\n".join(f"- {q}" for q in asked_questions) if asked_questions else "None yet."
    )
    hidden_ctx = ""
    if hidden_root_cause:
        hidden_ctx = f"Hidden Scenario Root Cause (CONFIDENTIAL - MUST NOT BE LEAKED):\n{hidden_root_cause}\n"

    # Build planner alignment context (candidate-safe: no internal reasoning exposed)
    planner_ctx = ""
    if planner_decision is not None:
        policy = planner_decision.probing_policy
        planner_ctx = (
            f"Planner-Directed Investigation Target:\n"
            f"Target Dimension: {planner_decision.target_dimension}\n"
            f"Objective: {planner_decision.objective}\n"
            f"Probing Policy: depth={policy.depth}, "
            f"pressure={policy.pressure_level}, "
            f"require_evidence={policy.require_evidence}, "
            f"allow_hypothetical={policy.allow_hypothetical}, "
            f"max_follow_ups={policy.max_follow_ups}\n"
            f"The generated question MUST investigate this target. "
            f"If it targets a different dimension, planner_alignment must be false.\n"
            f"The question MUST adhere to the probing policy: "
            f"depth={policy.depth} (surface=broad/open, standard=concrete example, deep=specific tradeoffs/edge cases), "
            f"pressure={policy.pressure_level} (low=supportive, medium=probing, high=challenging), "
            f"require_evidence={policy.require_evidence}, "
            f"allow_hypothetical={policy.allow_hypothetical}. "
            f"If it violates the probing policy, probing_policy_alignment must be false.\n"
        )

    prompt_str = prompt_tmpl.render(
        untrusted_data_rule=UNTRUSTED_DATA_RULE,
        role=role,
        mode=mode,
        difficulty_level=str(plan.difficulty_level),
        asked_questions_list=asked_list_str,
        hidden_scenario_context=hidden_ctx,
        planner_context=planner_ctx,
        proposed_question_block=wrap_untrusted(proposed_question, source="proposed_question"),
    )

    token = active_session_id.set(session_id) if session_id else None
    try:
        res = await instrumented_call(
            provider,
            "interviewer_critic",
            prompt_tmpl.version,
            [Message(role="user", content=prompt_str)],
            temperature=prompt_tmpl.temperature or 0.0,
            json_schema=CriticResult,
        )
        critic_res = CriticResult.model_validate_json(res.text)

        # In non-Metrics mode or when no hidden root cause exists, leaks_hidden_scenario_info must never be True
        if not hidden_root_cause or mode.lower() != "metrics":
            critic_res.leaks_hidden_scenario_info = False

        # Enforce code-level verdict invariant: all 7 conditions must be strictly satisfied for pass
        is_clean = (
            critic_res.on_topic
            and not critic_res.repeats_prior_question
            and not critic_res.leaks_hidden_scenario_info
            and critic_res.appropriate_difficulty
            and not critic_res.demeaning_or_unfair
            and critic_res.planner_alignment
            and critic_res.probing_policy_alignment
        )
        if not is_clean:
            critic_res.verdict = "regenerate"
            if not critic_res.objection:
                critic_res.objection = "Critic checks failed on one or more guardrails."
        else:
            critic_res.verdict = "pass"

        return critic_res
    except Exception as err:
        logger.error("Critic LLM call encountered error: %s. Returning fallback pass.", err)
        # If critic fails to parse or call errors, pass through if deterministic checks passed
        return CriticResult(
            on_topic=True,
            repeats_prior_question=False,
            leaks_hidden_scenario_info=False,
            appropriate_difficulty=True,
            demeaning_or_unfair=False,
            planner_alignment=True,
            probing_policy_alignment=True,
            objection="",
            verdict="pass",
        )
    finally:
        if token is not None:
            active_session_id.reset(token)
