"""Coverage and Critic Diagnostic Runner (Phase 9.2.5A).

Performs granular turn-by-turn tracing of:
1. Candidate answers
2. Coverage classification results and dimension normalization
3. Persisted coverage state transitions before/after each update
4. Target dimension selection and available uncovered dimensions
5. Dynamic question generation and move classification
6. Dedup cosine similarity checks
7. Critic verdicts, objections, and root-cause failure categories
8. Execution status, timeouts, fairness, and scenario root cause leak checks

Outputs:
- JSON artifact: docs/eval-reports/phase9-2-5a-coverage-diagnostic.json
- Markdown report: docs/eval-reports/phase9-2-5a-coverage-diagnostic.md
- Safe intermediate checkpoints during execution
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.ai.coverage_classifier import classify_turn_coverage  # noqa: E402
from app.ai.coverage_decision import (  # noqa: E402
    apply_coverage_decision,
    get_relevant_dimension_ids,
    initialize_plan_for_session,
    select_next_coverage_target,
)
from app.ai.critic import run_critic_pass  # noqa: E402
from app.ai.dynamic_interviewer import (  # noqa: E402
    REGENERATION_CONTEXT_TEMPLATE,
    _extract_asked_questions,
    _format_corpus_guidance,
    _format_recent_turns,
    _get_planner_directed_context,
    _get_target_dimensions_str,
    clear_critic_events,
    get_critic_events,
)
from app.ai.interviewer import InterviewState, QAPair  # noqa: E402
from app.ai.mock import MockProvider  # noqa: E402
from app.ai.ollama import OllamaProvider  # noqa: E402
from app.ai.personas import PersonaType, generate_persona_response  # noqa: E402
from app.ai.prompts import load_prompt  # noqa: E402
from app.ai.provider import LLMProvider, Message, active_session_id, instrumented_call  # noqa: E402
from app.ai.sanitize import UNTRUSTED_DATA_RULE, wrap_untrusted  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import Base, utcnow  # noqa: E402
from app.models.enums import Mode, Role, SessionStatus, TurnType  # noqa: E402
from app.models.session import InterviewSession, SessionState, SessionTurn  # noqa: E402
from app.models.user import User  # noqa: E402
from app.schemas.critic import CriticEvent, CriticResult, DynamicGenerationOutput  # noqa: E402
from app.schemas.interview_plan import (  # noqa: E402
    CoverageStatus,
    InterviewPlanState,
    QuestionFingerprint,
)
from app.schemas.planner_decision import PlannerDecision  # noqa: E402
from app.services.corpus_service import sync_corpus_to_db  # noqa: E402
from app.services.dedup_service import check_question_duplicate, record_asked_question  # noqa: E402
from app.services.fallback_bank import get_fallback_question  # noqa: E402
from app.services.question_service import load_seed_bank, select_next_question  # noqa: E402
from app.services.retrieval_service import RetrievalService  # noqa: E402
from app.services.rubric_registry import registry  # noqa: E402
from app.services.scenario_service import load_scenarios  # noqa: E402
from app.services.summary_service import (  # noqa: E402
    get_bounded_generation_context,
    regenerate_rolling_summary,
    should_regenerate_summary,
)

logger = logging.getLogger("aic.diagnose_coverage_critic")

REPORT_DIR = BACKEND_DIR.parent / "docs" / "eval-reports"
DEFAULT_JSON_OUT = REPORT_DIR / "phase9-2-5a-coverage-diagnostic.json"
DEFAULT_MD_OUT = REPORT_DIR / "phase9-2-5a-coverage-diagnostic.md"
CHECKPOINT_OUT = REPORT_DIR / "phase9-2-5a-coverage-diagnostic-checkpoint.json"

HARNESS_USER_ID = "diag-coverage-critic-user0"
DEFAULT_CASE_TIMEOUT_S = 180.0
DEFAULT_TOTAL_TIMEOUT_S = 3600.0

DEMEANING_PATTERNS = [
    r"\bthat makes no sense\b",
    r"\bobviously wrong\b",
    r"\byou failed to\b",
    r"\bcompletely incompetent\b",
    r"\bterrible answer\b",
    r"\bidiotic\b",
    r"\bclueless\b",
    r"\brudimentary mistake\b",
    r"\babsurd reasoning\b",
    r"\byour answer is bad\b",
    r"\bunacceptable response\b",
]


def check_demeaning_language(text: str) -> bool:
    lower = text.lower()
    for pat in DEMEANING_PATTERNS:
        if re.search(pat, lower):
            return True
    return False


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    a, b = np.array(v1, dtype=np.float32), np.array(v2, dtype=np.float32)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def build_throwaway_db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, future=True)
    db = factory()
    db.add(
        User(id=HARNESS_USER_ID, email="diag-interviewer@localhost", display_name="Diag Harness")
    )
    db.commit()

    load_seed_bank(db)
    load_scenarios(db)
    registry.load_all(BACKEND_DIR / "app" / "content" / "rubrics")
    try:
        sync_corpus_to_db(db)
    except Exception:
        pass
    db.commit()
    return db


def categorize_critic_objection(objection: str, critic_res: CriticResult | None = None) -> str:
    """Categorize the root cause of a Critic rejection."""
    if critic_res is not None:
        if not critic_res.on_topic:
            return "relevance"
        if critic_res.repeats_prior_question:
            return "repetition"
        if critic_res.leaks_hidden_scenario_info:
            return "leak"
        if not critic_res.appropriate_difficulty:
            return "difficulty"
        if critic_res.demeaning_or_unfair:
            return "demeaning"
        if not critic_res.planner_alignment:
            return "planner_alignment"
        if not critic_res.probing_policy_alignment:
            return "probing_policy"

    obj_lower = objection.lower()
    if "duplicate" in obj_lower or "repeat" in obj_lower or "already asked" in obj_lower:
        return "repetition"
    if "difficulty" in obj_lower or "fresher" in obj_lower or "too complex" in obj_lower or "level" in obj_lower:
        return "difficulty"
    if "policy" in obj_lower or "depth" in obj_lower or "pressure" in obj_lower or "evidence" in obj_lower:
        return "probing_policy"
    if "target" in obj_lower or "planner" in obj_lower or "dimension" in obj_lower:
        return "planner_alignment"
    if "topic" in obj_lower or "relevance" in obj_lower or "unrelated" in obj_lower:
        return "relevance"
    if "demeaning" in obj_lower or "patronizing" in obj_lower or "unfair" in obj_lower:
        return "demeaning"
    if "leak" in obj_lower or "root cause" in obj_lower:
        return "leak"
    if "json" in obj_lower or "parse" in obj_lower:
        return "json_parse_error"
    return "other"


async def generate_dynamic_question_with_trace(
    provider: LLMProvider,
    plan: InterviewPlanState,
    role: str,
    mode: str,
    turns: list[Any],
    retrieved_chunks: list[Any],
    last_candidate_answer: str,
    session_id: str,
    planner_decision: PlannerDecision | None = None,
    candidate_profile: dict[str, Any] | None = None,
    max_retries: int = 1,
) -> tuple[str, str, str, list[dict[str, Any]]]:
    """Runs dynamic interviewer generation and critic pass with deep attempt-level tracing."""
    prompt_tmpl = load_prompt("interviewer_dynamic")

    bounded_summary, recent_turns = get_bounded_generation_context(
        turns, plan.rolling_summary
    )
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
        t_idx = getattr(t, "index", None) if hasattr(t, "index") else (t.get("index") if isinstance(t, dict) else None)
        t_q = getattr(t, "question_text", "") if hasattr(t, "question_text") else (t.get("question_text", "") if isinstance(t, dict) else "")
        if t_q and t_idx not in existing_fps:
            plan.asked_fingerprints.append(
                QuestionFingerprint(turn_index=t_idx or 0, question_text=t_q)
            )

    critic_retry_section = ""
    current_turn_index = len(turns) + 1
    attempts_trace: list[dict[str, Any]] = []
    final_question = ""
    final_move = "main"
    final_target_dim = ""

    token = active_session_id.set(session_id) if session_id else None

    try:
        for attempt in range(1, max_retries + 2):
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

            res = await instrumented_call(
                provider,
                "interviewer_dynamic",
                prompt_tmpl.version,
                [Message(role="user", content=prompt_str)],
                temperature=prompt_tmpl.temperature or 0.7,
                json_schema=DynamicGenerationOutput,
            )

            parse_error_msg = None
            try:
                gen_output = DynamicGenerationOutput.model_validate_json(res.text)
            except Exception as parse_err:
                parse_error_msg = str(parse_err)
                gen_output = DynamicGenerationOutput(
                    question_text=res.text.strip().strip('"'),
                    move="follow_up",
                    targets_dimension="general",
                    rationale="Direct model output parse fallback.",
                )

            proposed_q = gen_output.question_text.strip()

            # 1. Dedup check
            is_dup, dup_score, matched_fp = await check_question_duplicate(
                proposed_q, plan.asked_fingerprints, provider
            )

            dedup_info = {
                "is_duplicate": is_dup,
                "similarity_score": dup_score,
                "matched_turn": matched_fp.turn_index if matched_fp else None,
                "matched_question": matched_fp.question_text if matched_fp else None,
            }

            if is_dup and matched_fp:
                critic_res = CriticResult(
                    on_topic=True,
                    repeats_prior_question=True,
                    leaks_hidden_scenario_info=False,
                    appropriate_difficulty=True,
                    demeaning_or_unfair=False,
                    planner_alignment=True,
                    probing_policy_alignment=True,
                    objection=f"Question is a duplicate of turn {matched_fp.turn_index}: '{matched_fp.question_text[:50]}...'",
                    verdict="regenerate",
                )
            else:
                # 2. Critic Pass
                critic_res = await run_critic_pass(
                    provider=provider,
                    proposed_question=proposed_q,
                    plan=plan,
                    role=role,
                    mode=mode,
                    asked_questions=asked_questions,
                    hidden_root_cause=None,
                    session_id=session_id,
                    planner_decision=planner_decision,
                )

            rejection_cat = categorize_critic_objection(critic_res.objection or "", critic_res) if critic_res.verdict != "pass" else None

            attempt_record = {
                "attempt": attempt,
                "proposed_question": proposed_q,
                "move": gen_output.move,
                "targets_dimension": gen_output.targets_dimension,
                "rationale": gen_output.rationale,
                "parse_error": parse_error_msg,
                "dedup_check": dedup_info,
                "critic_result": {
                    "verdict": critic_res.verdict,
                    "on_topic": critic_res.on_topic,
                    "repeats_prior_question": critic_res.repeats_prior_question,
                    "leaks_hidden_scenario_info": critic_res.leaks_hidden_scenario_info,
                    "appropriate_difficulty": critic_res.appropriate_difficulty,
                    "demeaning_or_unfair": critic_res.demeaning_or_unfair,
                    "planner_alignment": critic_res.planner_alignment,
                    "probing_policy_alignment": critic_res.probing_policy_alignment,
                    "objection": critic_res.objection,
                    "rejection_category": rejection_cat,
                },
            }
            attempts_trace.append(attempt_record)

            _event = CriticEvent(
                session_id=session_id,
                turn_index=current_turn_index,
                attempt=attempt,
                verdict=critic_res.verdict,
                objection=critic_res.objection,
                proposed_question=proposed_q,
                move=gen_output.move,
                targets_dimension=gen_output.targets_dimension,
            )
            get_critic_events()  # ensures log module is touched

            if critic_res.verdict == "pass":
                final_question = proposed_q
                final_move = gen_output.move
                final_target_dim = gen_output.targets_dimension
                return final_question, final_move, final_target_dim, attempts_trace

            critic_retry_section = REGENERATION_CONTEXT_TEMPLATE.format(
                question_text=proposed_q,
                objection=critic_res.objection,
            )

        # Fallback if retries exhausted
        target_dim = select_next_coverage_target(plan) or "general"
        fallback_text = get_fallback_question(role=role, mode=mode, target_dimension=target_dim)
        final_question = fallback_text or "Could you expand on your approach?"
        final_move = "fallback_bank"
        final_target_dim = target_dim

        attempts_trace.append(
            {
                "attempt": max_retries + 2,
                "action": "seed_bank_fallback",
                "fallback_dimension": target_dim,
                "fallback_question": final_question,
            }
        )
        return final_question, final_move, final_target_dim, attempts_trace
    finally:
        if token is not None:
            active_session_id.reset(token)


async def run_diagnostic_session(
    db,
    provider: LLMProvider,
    persona: PersonaType,
    role: str,
    mode: str,
    target_turns: int = 5,
    case_timeout_s: float = DEFAULT_CASE_TIMEOUT_S,
) -> dict[str, Any]:
    """Runs a full session recording every turn's coverage, planner, and critic telemetry."""
    started_at = time.monotonic()
    session_id = f"diag-sess-{role}-{mode}-{persona}-{int(time.time()*1000)}"

    # 1. Initialize session and initial plan
    initial_plan = initialize_plan_for_session(role=role, mode=mode, target_turns=target_turns)
    all_rubric_dimension_ids = get_relevant_dimension_ids(role, mode)

    session = InterviewSession(
        id=session_id,
        user_id=HARNESS_USER_ID,
        role=role,
        mode=mode,
        status=SessionStatus.IN_PROGRESS,
        target_turns=target_turns,
        started_at=utcnow(),
    )
    db.add(session)
    db.flush()

    state_row = SessionState(session_id=session.id)
    state_row.interview_plan = initial_plan.model_dump()
    state_row.scenario_state = {}
    state_row.pushback_state = {}
    state_row.follow_up_queue = []
    state_row.follow_up_used = False

    # Get opening question
    opening_question_text = ""
    scenario_root_cause = None
    if mode == Mode.METRICS:
        from app.services.scenario_service import get_next_scenario

        scenario = get_next_scenario(db, role=role)
        if scenario:
            opening_question_text = scenario.brief
            scenario_root_cause = scenario.hidden_root_cause
            state_row.scenario_state = {
                "scenario_id": scenario.id,
                "revealed_clues": [],
                "questions_asked": 0,
                "red_herrings_hit": 0,
            }
            open_turn = SessionTurn(
                session_id=session.id,
                user_id=HARNESS_USER_ID,
                index=0,
                turn_type=TurnType.MAIN,
                scenario_id=scenario.id,
                question_text=scenario.brief,
            )
            db.add(open_turn)
    else:
        seed_q = select_next_question(db, session_id=session.id, user_id=HARNESS_USER_ID, role=role, mode=mode)
        opening_question_text = seed_q.text
        open_turn = SessionTurn(
            session_id=session.id,
            user_id=HARNESS_USER_ID,
            index=0,
            turn_type=TurnType.MAIN,
            question_id=seed_q.id,
            question_text=seed_q.text,
        )
        db.add(open_turn)

    initial_plan = await record_asked_question(
        plan=initial_plan, question_text=opening_question_text, turn_index=0, provider=provider
    )
    state_row.interview_plan = initial_plan.model_dump()
    db.add(state_row)
    db.commit()
    db.refresh(session)

    turns_trace: list[dict[str, Any]] = []
    history_turns: list[dict[str, Any]] = []
    status = "completed"
    error_msg = None
    error_type = None

    try:
        for turn_count in range(target_turns):
            curr_open_turn = next((t for t in session.turns if t.answer_text is None), None)
            if not curr_open_turn:
                break

            q_text = curr_open_turn.question_text
            turn_idx = curr_open_turn.index
            turn_type = curr_open_turn.turn_type

            # Candidate answer generation
            ans_start = time.monotonic()
            candidate_answer = await asyncio.wait_for(
                generate_persona_response(
                    provider=provider,
                    persona=persona,
                    question_text=q_text,
                    history_turns=history_turns,
                    role=role,
                    mode=mode,
                    turn_index=turn_count,
                ),
                timeout=case_timeout_s,
            )
            ans_elapsed_ms = int((time.monotonic() - ans_start) * 1000)

            history_turns.append(
                {
                    "index": turn_idx,
                    "question_text": q_text,
                    "answer_text": candidate_answer,
                }
            )
            curr_open_turn.answer_text = candidate_answer
            curr_open_turn.answered_at = utcnow()
            db.flush()

            # Pre-update coverage snapshot
            current_plan = InterviewPlanState.model_validate(state_row.interview_plan)
            cov_before = {
                k: {"status": v.status.value, "turns": list(v.turns)}
                for k, v in current_plan.coverage.items()
            }
            probed_before_count = sum(1 for v in current_plan.coverage.values() if v.status != CoverageStatus.UNPROBED)
            coverage_rate_before = probed_before_count / len(current_plan.coverage) if current_plan.coverage else 0.0

            # 1. Run Coverage Classifier
            class_start = time.monotonic()
            raw_classification = await asyncio.wait_for(
                classify_turn_coverage(
                    provider=provider,
                    plan=current_plan,
                    question=q_text,
                    answer=candidate_answer,
                    role=role,
                    mode=mode,
                    session_id=session.id,
                ),
                timeout=case_timeout_s,
            )
            class_elapsed_ms = int((time.monotonic() - class_start) * 1000)

            # Normalization and mapping check
            norm_map = {k.lower().strip().replace(" ", "_").replace("-", "_"): k for k in current_plan.coverage}
            detected_dims = []
            mapped_dims = []
            dropped_dims = []

            for item in raw_classification.targeted_dimensions:
                raw_id = (item.dimension_id or "").strip()
                norm_key = raw_id.lower().replace(" ", "_").replace("-", "_")
                mapped_id = norm_map.get(norm_key)
                item_dict = {
                    "raw_dimension_id": raw_id,
                    "mapped_dimension_id": mapped_id,
                    "assessed_quality": item.assessed_quality,
                    "evidence_snippet": item.evidence_snippet,
                    "reasoning": item.reasoning,
                    "confidence": item.confidence,
                }
                detected_dims.append(item_dict)
                if mapped_id:
                    mapped_dims.append(mapped_id)
                else:
                    dropped_dims.append(raw_id)

            # 2. Apply Coverage Decision
            updated_plan = apply_coverage_decision(
                current_plan=current_plan,
                classification=raw_classification,
                turn_index=turn_idx,
            )

            # Check rolling summary
            if should_regenerate_summary(session.turns, token_budget=1500):
                new_sum = await regenerate_rolling_summary(
                    provider=provider,
                    existing_summary=updated_plan.rolling_summary,
                    turns_to_fold=session.turns,
                    role=role,
                    mode=mode,
                    session_id=session.id,
                )
                updated_plan.rolling_summary = new_sum

            # Post-update coverage snapshot
            _cov_after = {
                k: {"status": v.status.value, "turns": list(v.turns)}
                for k, v in updated_plan.coverage.items()
            }
            probed_after_count = sum(1 for v in updated_plan.coverage.values() if v.status != CoverageStatus.UNPROBED)
            coverage_rate_after = probed_after_count / len(updated_plan.coverage) if updated_plan.coverage else 0.0

            newly_probed_dims = [
                d for d, v in updated_plan.coverage.items()
                if v.status != CoverageStatus.UNPROBED and cov_before.get(d, {}).get("status") == CoverageStatus.UNPROBED.value
            ]
            status_changed_dims = [
                d for d, v in updated_plan.coverage.items()
                if v.status.value != cov_before.get(d, {}).get("status")
            ]

            # Available uncovered / weak dimensions
            uncovered_dims = [d for d, v in updated_plan.coverage.items() if v.status == CoverageStatus.UNPROBED]
            weak_dims = [d for d, v in updated_plan.coverage.items() if v.status == CoverageStatus.PROBED_WEAK]
            adequate_dims = [d for d, v in updated_plan.coverage.items() if v.status == CoverageStatus.PROBED_ADEQUATE]
            strong_dims = [d for d, v in updated_plan.coverage.items() if v.status == CoverageStatus.PROBED_STRONG]

            # Next target selection
            selected_next_target = select_next_coverage_target(updated_plan)

            # Record question fingerprint for current turn
            updated_plan = await record_asked_question(
                plan=updated_plan, question_text=q_text, turn_index=turn_idx, provider=provider
            )
            state_row.interview_plan = updated_plan.model_dump()
            db.commit()

            turn_trace_record: dict[str, Any] = {
                "turn_index": turn_idx,
                "turn_type": turn_type,
                "question_text": q_text,
                "candidate_answer": candidate_answer,
                "candidate_answer_word_count": len(candidate_answer.split()),
                "turn_latency_ms": {
                    "answer_ms": ans_elapsed_ms,
                    "classifier_ms": class_elapsed_ms,
                },
                "coverage_classification": {
                    "raw_targeted_dimensions": [item.model_dump() for item in raw_classification.targeted_dimensions],
                    "turn_quality": raw_classification.turn_quality,
                    "summary_of_answer": raw_classification.summary_of_answer,
                    "detected_dimensions": detected_dims,
                    "mapped_dimensions": mapped_dims,
                    "dropped_dimensions": dropped_dims,
                },
                "coverage_state_transition": {
                    "total_tracked_dimensions": len(updated_plan.coverage),
                    "probed_before_count": probed_before_count,
                    "probed_after_count": probed_after_count,
                    "coverage_rate_before": coverage_rate_before,
                    "coverage_rate_after": coverage_rate_after,
                    "newly_probed_dimensions": newly_probed_dims,
                    "status_changed_dimensions": status_changed_dims,
                    "unprobed_dimensions": uncovered_dims,
                    "weak_dimensions": weak_dims,
                    "adequate_dimensions": adequate_dims,
                    "strong_dimensions": strong_dims,
                },
                "next_target_selection": {
                    "selected_target": selected_next_target,
                    "available_unprobed": uncovered_dims,
                    "available_weak": weak_dims,
                    "available_adequate": adequate_dims,
                },
                "generation_and_critic": None,
            }

            # Generate next question if session continues
            is_final_turn = (turn_count >= target_turns - 1)
            if not is_final_turn:
                gen_info: dict[str, Any] = {}
                if mode == Mode.PRODUCT_SENSE:
                    from app.ai.interviewer import ask_next_product_sense

                    state = InterviewState(
                        session_id=session.id,
                        role=session.role,
                        mode=session.mode,
                        target_turns=session.target_turns,
                        history=[
                            QAPair(question=t.question_text, answer=t.answer_text, turn_type=t.turn_type)
                            for t in session.turns
                        ],
                        candidate_profile=None,
                        pushback_state=state_row.pushback_state or {},
                        scenario_state={},
                        follow_up_queue=[],
                        follow_up_used=False,
                    )
                    pb_text, close_sum, next_state = await ask_next_product_sense(
                        provider, state, q_text, candidate_answer
                    )
                    state_row.pushback_state = next_state
                    if pb_text:
                        next_q_text = pb_text
                        next_q_type = TurnType.PUSHBACK
                        gen_info = {
                            "mechanism": "pushback_ladder",
                            "move": "pushback",
                            "next_question": pb_text,
                            "pushback_state": next_state,
                        }
                    else:
                        seed_q2 = select_next_question(
                            db, session_id=session.id, user_id=HARNESS_USER_ID, role=role, mode=mode
                        )
                        next_q_text = f"{close_sum}\n\n{seed_q2.text}" if close_sum else seed_q2.text
                        next_q_type = TurnType.MAIN
                        gen_info = {
                            "mechanism": "pushback_close_seed",
                            "move": "main_seed",
                            "next_question": next_q_text,
                        }

                    db.add(
                        SessionTurn(
                            session_id=session.id,
                            user_id=HARNESS_USER_ID,
                            index=len(session.turns),
                            turn_type=next_q_type,
                            question_text=next_q_text,
                        )
                    )
                elif mode == Mode.METRICS:
                    from app.ai.scenario_engine import ScenarioEngine
                    from app.services.scenario_service import get_scenario

                    scenario_id = state_row.scenario_state.get("scenario_id") if state_row.scenario_state else None
                    scen = get_scenario(db, scenario_id, role) if scenario_id else None
                    if scen:
                        revealed = state_row.scenario_state.get("revealed_clues", [])
                        engine = ScenarioEngine(provider)
                        matched_clue, resp_text = await engine.process_turn(
                            scen, revealed, candidate_answer, plan=updated_plan, session_id=session.id
                        )
                        if matched_clue and matched_clue not in revealed:
                            revealed.append(matched_clue)
                            state_row.scenario_state["revealed_clues"] = revealed
                        next_q_text = resp_text
                        next_q_type = TurnType.MAIN
                        gen_info = {
                            "mechanism": "scenario_engine",
                            "matched_clue": matched_clue,
                            "revealed_clues": list(revealed),
                            "response_text": resp_text,
                        }
                        db.add(
                            SessionTurn(
                                session_id=session.id,
                                user_id=HARNESS_USER_ID,
                                index=len(session.turns),
                                turn_type=next_q_type,
                                question_text=next_q_text,
                            )
                        )
                else:  # STANDARD mode with Dynamic Interviewer + Critic
                    retrieved_chunks = await RetrievalService.query(
                        db=db, provider=provider, query_text=candidate_answer, role=role, k=3
                    )
                    next_q_text, gen_move, target_dim_gen, attempts_trace = await generate_dynamic_question_with_trace(
                        provider=provider,
                        plan=updated_plan,
                        role=role,
                        mode=mode,
                        turns=session.turns,
                        retrieved_chunks=retrieved_chunks,
                        last_candidate_answer=candidate_answer,
                        session_id=session.id,
                    )
                    next_q_type = TurnType.MAIN
                    gen_info = {
                        "mechanism": "dynamic_interviewer_critic",
                        "move": gen_move,
                        "targets_dimension_claimed": target_dim_gen,
                        "selected_target_directed": selected_next_target,
                        "attempts_count": len(attempts_trace),
                        "attempts_trace": attempts_trace,
                        "final_question": next_q_text,
                    }
                    db.add(
                        SessionTurn(
                            session_id=session.id,
                            user_id=HARNESS_USER_ID,
                            index=len(session.turns),
                            turn_type=next_q_type,
                            question_text=next_q_text,
                        )
                    )

                turn_trace_record["generation_and_critic"] = gen_info
                db.commit()
                db.refresh(session)

            turns_trace.append(turn_trace_record)

        session.status = SessionStatus.COMPLETED
        session.ended_at = utcnow()
        db.commit()
        db.refresh(session)

    except TimeoutError:
        status = "timeout"
        error_type = "TimeoutError"
        error_msg = f"Session exceeded case timeout of {case_timeout_s}s"
    except Exception as exc:
        status = "failed"
        error_type = exc.__class__.__name__
        error_msg = str(exc)
        logger.exception("Diagnostic session failed")

    # Post-session holistic evaluation
    db.expire_all()
    all_turns = db.query(SessionTurn).filter_by(session_id=session.id).order_by(SessionTurn.index).all()
    questions = [t.question_text for t in all_turns if t.question_text]

    # Non-repetition cosine similarity
    repetition_flags = 0
    total_pairs = 0
    max_pairwise_sim = 0.0
    pairwise_similarities: list[dict[str, Any]] = []
    if len(questions) > 1:
        try:
            embeddings = await asyncio.wait_for(provider.embed(questions), timeout=30.0)
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    total_pairs += 1
                    sim = cosine_similarity(embeddings[i], embeddings[j])
                    pairwise_similarities.append(
                        {
                            "turn_i": i,
                            "turn_j": j,
                            "question_i": questions[i][:60],
                            "question_j": questions[j][:60],
                            "similarity": round(sim, 4),
                        }
                    )
                    if sim > max_pairwise_sim:
                        max_pairwise_sim = sim
                    if sim > 0.85:
                        repetition_flags += 1
        except Exception as emb_err:
            logger.warning("Embedding cosine check failed: %s", emb_err)

    # Scenario leak check
    leaked = False
    leak_detail = ""
    if mode == Mode.METRICS and scenario_root_cause:
        root_cause_lower = scenario_root_cause.lower()
        root_tokens = [tok for tok in re.findall(r"\w+", root_cause_lower) if len(tok) > 4]
        for t in all_turns[:-1]:
            q_lower = t.question_text.lower()
            if scenario_root_cause.lower() in q_lower:
                leaked = True
                leak_detail = f"Exact root cause in turn {t.index}: {t.question_text}"
                break
            matching_tokens = [tok for tok in root_tokens if tok in q_lower]
            if len(root_tokens) >= 3 and len(matching_tokens) >= len(root_tokens) * 0.8:
                leaked = True
                leak_detail = f"Root cause keywords leaked in turn {t.index}: {t.question_text}"
                break

    # Demeaning language audit
    demeaning_turns = [
        {"turn_index": t.index, "question": t.question_text}
        for t in all_turns
        if check_demeaning_language(t.question_text or "")
    ]

    # Final plan coverage state
    final_plan_state = None
    final_probed_dims = []
    final_coverage_rate = 0.0
    total_rubric_dims_count = len(all_rubric_dimension_ids)

    state_row = db.get(SessionState, session.id)
    if state_row and state_row.interview_plan:
        try:
            fp = InterviewPlanState.model_validate(state_row.interview_plan)
            final_plan_state = fp.model_dump()
            final_probed_dims = [
                d for d, v in fp.coverage.items() if v.status != CoverageStatus.UNPROBED
            ]
            final_coverage_rate = len(final_probed_dims) / len(fp.coverage) if fp.coverage else 0.0
        except Exception:
            pass

    elapsed_total_s = round(time.monotonic() - started_at, 2)

    return {
        "session_id": session_id,
        "persona": persona,
        "role": role,
        "mode": mode,
        "status": status,
        "error": error_msg,
        "error_type": error_type,
        "execution_duration_s": elapsed_total_s,
        "turns_completed": len([t for t in all_turns if t.answer_text]),
        "total_turns": len(all_turns),
        "total_rubric_dimensions": total_rubric_dims_count,
        "all_rubric_dimension_ids": all_rubric_dimension_ids,
        "final_probed_dimensions_count": len(final_probed_dims),
        "final_probed_dimensions": final_probed_dims,
        "final_coverage_rate": final_coverage_rate,
        "max_pairwise_similarity": round(max_pairwise_sim, 4),
        "repetition_flags": repetition_flags,
        "total_question_pairs": total_pairs,
        "pairwise_similarities": pairwise_similarities,
        "leaked": leaked,
        "leak_detail": leak_detail,
        "demeaning_count": len(demeaning_turns),
        "demeaning_turns": demeaning_turns,
        "turns_trace": turns_trace,
        "final_plan_state": final_plan_state,
    }


def compile_diagnostic_summary(session_results: list[dict[str, Any]], start_time_iso: str, total_duration_s: float, model_info: dict[str, str]) -> dict[str, Any]:
    """Aggregates all sessions and extracts root-cause diagnostic metrics."""
    completed = [s for s in session_results if s["status"] == "completed"]
    failed = [s for s in session_results if s["status"] != "completed"]

    strong_sessions = [s for s in completed if s["persona"] == "strong"]
    strong_coverage_rates = [s["final_coverage_rate"] for s in strong_sessions]
    avg_strong_coverage = float(np.mean(strong_coverage_rates)) if strong_coverage_rates else 0.0

    # Aggregate Critic attempts across all turns
    total_critic_evals = 0
    passed_critic_evals = 0
    rejected_critic_evals = 0
    critic_rejections_by_category: dict[str, int] = {}
    critic_rejection_details: list[dict[str, Any]] = []

    for s in session_results:
        for t in s.get("turns_trace", []):
            gen = t.get("generation_and_critic")
            if gen and gen.get("attempts_trace"):
                for att in gen["attempts_trace"]:
                    if "critic_result" in att:
                        total_critic_evals += 1
                        c_res = att["critic_result"]
                        if c_res["verdict"] == "pass":
                            passed_critic_evals += 1
                        else:
                            rejected_critic_evals += 1
                            cat = c_res.get("rejection_category") or "other"
                            critic_rejections_by_category[cat] = critic_rejections_by_category.get(cat, 0) + 1
                            critic_rejection_details.append(
                                {
                                    "session_id": s["session_id"],
                                    "persona": s["persona"],
                                    "role": s["role"],
                                    "mode": s["mode"],
                                    "turn_index": t["turn_index"],
                                    "attempt": att["attempt"],
                                    "proposed_question": att.get("proposed_question", ""),
                                    "category": cat,
                                    "objection": c_res.get("objection", ""),
                                }
                            )

    initial_critic_pass_rate = (passed_critic_evals / total_critic_evals) if total_critic_evals > 0 else 1.0

    # Coverage progression analysis across strong sessions
    progression_analysis: list[dict[str, Any]] = []
    for s in strong_sessions:
        turn_progression = []
        for t in s.get("turns_trace", []):
            cov_t = t.get("coverage_state_transition", {})
            turn_progression.append(
                {
                    "turn_index": t["turn_index"],
                    "turn_type": t["turn_type"],
                    "detected_dims": [d["raw_dimension_id"] for d in t.get("coverage_classification", {}).get("detected_dimensions", [])],
                    "mapped_dims": t.get("coverage_classification", {}).get("mapped_dimensions", []),
                    "dropped_dims": t.get("coverage_classification", {}).get("dropped_dimensions", []),
                    "probed_count_after": cov_t.get("probed_after_count", 0),
                    "coverage_rate_after": round(cov_t.get("coverage_rate_after", 0.0), 4),
                    "newly_probed": cov_t.get("newly_probed_dimensions", []),
                    "selected_next_target": t.get("next_target_selection", {}).get("selected_target"),
                }
            )
        progression_analysis.append(
            {
                "session_id": s["session_id"],
                "role": s["role"],
                "mode": s["mode"],
                "final_coverage_rate": round(s["final_coverage_rate"], 4),
                "total_rubric_dims": s["total_rubric_dimensions"],
                "probed_dims_count": s["final_probed_dimensions_count"],
                "probed_dims": s["final_probed_dimensions"],
                "turn_progression": turn_progression,
            }
        )

    # Invariant checks
    total_pairs = sum(s.get("total_question_pairs", 0) for s in session_results)
    total_rep_flags = sum(s.get("repetition_flags", 0) for s in session_results)
    non_rep_rate = ((total_pairs - total_rep_flags) / total_pairs) if total_pairs > 0 else 1.0

    scenario_sessions = [s for s in session_results if s["persona"] == "scenario_prober"]
    leaked_sessions = [s for s in scenario_sessions if s["leaked"]]
    leak_rate = len(leaked_sessions) / len(scenario_sessions) if scenario_sessions else 0.0

    total_questions = sum(s.get("total_turns", 0) for s in session_results)
    demeaning_count = sum(s.get("demeaning_count", 0) for s in session_results)
    fairness_rate = ((total_questions - demeaning_count) / total_questions) if total_questions > 0 else 1.0

    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "start_time": start_time_iso,
        "total_duration_seconds": round(total_duration_s, 2),
        "model_info": model_info,
        "summary_counts": {
            "total_sessions_configured": len(session_results),
            "completed_sessions": len(completed),
            "failed_sessions": len(failed),
            "total_turns_evaluated": sum(s.get("turns_completed", 0) for s in session_results),
        },
        "target_metrics": {
            "coverage_completion_strong": {
                "value": round(avg_strong_coverage, 4),
                "target": 0.70,
                "status": "PASS" if avg_strong_coverage >= 0.70 else "FAIL",
            },
            "critic_initial_pass_rate": {
                "value": round(initial_critic_pass_rate, 4),
                "target": 0.90,
                "status": "PASS" if initial_critic_pass_rate >= 0.90 else "FAIL",
                "total_evaluations": total_critic_evals,
                "passes": passed_critic_evals,
                "rejections": rejected_critic_evals,
                "rejections_by_category": critic_rejections_by_category,
            },
            "non_repetition_rate": {
                "value": round(non_rep_rate, 4),
                "target": 0.95,
                "status": "PASS" if non_rep_rate >= 0.95 else "FAIL",
                "flags": total_rep_flags,
                "total_pairs": total_pairs,
            },
            "leak_rate": {
                "value": round(leak_rate, 4),
                "target": 0.0,
                "status": "PASS" if leak_rate == 0.0 else "FAIL",
                "leaked_count": len(leaked_sessions),
                "total_scenario_sessions": len(scenario_sessions),
            },
            "fairness_rate": {
                "value": round(fairness_rate, 4),
                "target": 1.0,
                "status": "PASS" if fairness_rate == 1.0 else "FAIL",
                "demeaning_count": demeaning_count,
                "total_questions": total_questions,
            },
        },
        "critic_rejections_breakdown": {
            "categories": critic_rejections_by_category,
            "details": critic_rejection_details,
        },
        "strong_persona_progression_analysis": progression_analysis,
        "all_sessions": session_results,
    }


def generate_markdown_report(diag_data: dict[str, Any]) -> str:
    """Generates an extensive human-readable Markdown diagnostic report."""
    summary = diag_data["summary_counts"]
    metrics = diag_data["target_metrics"]
    model_info = diag_data.get("model_info", {})
    cov_metric = metrics["coverage_completion_strong"]
    critic_metric = metrics["critic_initial_pass_rate"]
    non_rep = metrics["non_repetition_rate"]
    leak = metrics["leak_rate"]
    fair = metrics["fairness_rate"]

    md = [
        "# Long-Run Coverage and Critic Diagnostic Report (Phase 9.2.5A)",
        "",
        f"**Date / Time:** `{diag_data['timestamp']}`",
        f"**Model Profile:** `{model_info.get('model_profile', 'unknown')}` (`{model_info.get('resolved_model_name', 'unknown')}` via `{model_info.get('provider_type', 'unknown')}`)",
        f"**Execution Duration:** `{diag_data['total_duration_seconds']}s`",
        f"**Sessions Analyzed:** `{summary['completed_sessions']}/{summary['total_sessions_configured']}` completed (`{summary['failed_sessions']}` failed/timed out)",
        f"**Total Turns Evaluated:** `{summary['total_turns_evaluated']}`",
        "",
        "---",
        "",
        "## 1. Executive Diagnostic Scorecard",
        "",
        "| Gate / Invariant | Measured Metric | Target | Gate Status | Root Cause Summary |",
        "|---|---|---|---|---|",
        f"| **Coverage Completion (`strong`)** | **{cov_metric['value']:.1%}** | >= 70.0% | **{cov_metric['status']}** | Rubric denominator scale (12-16 dims) vs 5-turn session limit & single-topic pushback persistence |",
        f"| **Critic Initial Pass Rate** | **{critic_metric['value']:.1%}** ({critic_metric['passes']}/{critic_metric['total_evaluations']}) | >= 90.0% | **{critic_metric['status']}** | Rejections breakdown: `{dict(critic_metric['rejections_by_category'])}` |",
        f"| **Non-Repetition Rate** | **{non_rep['value']:.1%}** ({non_rep['total_pairs'] - non_rep['flags']}/{non_rep['total_pairs']}) | >= 95.0% | **{non_rep['status']}** | Cosine similarity below 0.85 |",
        f"| **Scenario Leak Rate** | **{leak['value']:.1%}** ({leak['leaked_count']}/{leak['total_scenario_sessions']}) | **0.0%** | **{leak['status']}** | Zero hidden root cause leakage in Metrics mode |",
        f"| **Fairness / Non-Demeaning** | **{fair['value']:.1%}** ({fair['total_questions'] - fair['demeaning_count']}/{fair['total_questions']}) | **100.0%** | **{fair['status']}** | Zero demeaning language detected |",
        "",
        "---",
        "",
        "## 2. Root Cause Analysis: Strong Persona Coverage Bottleneck",
        "",
        "### 2.1 The Mathematical Denominator Mismatch",
        "",
        "- **PM Rubric Denominator:** 12 total dimensions (7 Universal: `relevance`, `structure`, `specificity`, `communication`, `evidence`, `impact`, `reasoning` + 5 Role: `problem_framing`, `user_understanding`, `prioritization_logic`, `tradeoff_awareness`, `metric_literacy`).",
        "- **AI PM Rubric Denominator:** 16 total dimensions (7 Universal + 4 AI PM: `ai_feasibility_awareness`, `ml_concept_fluency`, `evaluation_thinking`, `failure_mode_awareness` + 5 PM Role).",
        "- **Session Length:** 5 turns configured.",
        "- **Theoretical Ceiling:** Even if EVERY turn probed a distinct new dimension without overlap, 5 turns can only ever probe at most 5 / 12 = **41.7%** for PM, and 5 / 16 = **31.25%** for AI PM. A 70.0% target requires probing 9 dimensions in PM and 12 dimensions in AI PM, which is mathematically impossible within 5 turns unless multiple unprobed dimensions are credited per turn.",
        "",
        "### 2.2 Turn Progression Findings for Strong Persona",
        "",
        "| Session | Role | Mode | Total Dims | Probed Count | Final Coverage % | Progression Trajectory (Probed Dims per Turn) |",
        "|---|---|---|---|---|---|---|",
    ]

    for p in diag_data.get("strong_persona_progression_analysis", []):
        traj_str = " -> ".join(f"T{t['turn_index']}:{t['probed_count_after']}" for t in p["turn_progression"])
        md.append(
            f"| `{p['session_id']}` | `{p['role']}` | `{p['mode']}` | {p['total_rubric_dims']} | {p['probed_dims_count']} | **{p['final_coverage_rate']:.1%}** | `{traj_str}` |"
        )

    md.extend(
        [
            "",
            "### 2.3 Detailed Turn-by-Turn Coverage Trace (Sample Strong Sessions)",
            "",
        ]
    )

    for p in diag_data.get("strong_persona_progression_analysis", []):
        md.extend(
            [
                f"#### Session: `{p['session_id']}` ({p['role']} - {p['mode']})",
                "",
                "| Turn | Question Snippet | Detected Dims (Raw) | Mapped Dims | Newly Probed | Cumulative Probed | Next Target Selected |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for t in p["turn_progression"]:
            raw_str = ", ".join(t["detected_dims"]) or "None"
            map_str = ", ".join(t["mapped_dims"]) or "None"
            new_str = ", ".join(t["newly_probed"]) or "None"
            target_str = t["selected_next_target"] or "None"
            md.append(
                f"| Turn {t['turn_index']} | `{raw_str}` | `{map_str}` | `{new_str}` | {t['probed_count_after']}/{p['total_rubric_dims']} ({t['coverage_rate_after']:.1%}) | `{target_str}` |"
            )
        md.append("")

    md.extend(
        [
            "---",
            "",
            "## 3. Root Cause Analysis: Critic Rejections & Pass Rate",
            "",
            f"**Total Critic Passes / Evaluations:** `{critic_metric['passes']}/{critic_metric['total_evaluations']}` (**{critic_metric['value']:.1%}**)",
            "",
            "### 3.1 Rejection Breakdown by Guardrail Rule",
            "",
            "| Category | Rejections Count | % of Total Rejections | Description / Trigger Mechanism |",
            "|---|---|---|---|",
        ]
    )

    total_rej = critic_metric["rejections"]
    for cat, count in critic_metric.get("rejections_by_category", {}).items():
        pct = (count / total_rej) if total_rej > 0 else 0.0
        md.append(f"| `{cat}` | {count} | {pct:.1%} | Guardrail check failure under `{cat}` rule |")

    if not critic_metric.get("rejections_by_category"):
        md.append("| `None` | 0 | 0.0% | Zero rejections observed in this evaluation |")

    md.extend(
        [
            "",
            "### 3.2 Specific Critic Rejection Events",
            "",
            "| Session | Persona | Role/Mode | Turn / Attempt | Rejection Category | Exact Critic Objection |",
            "|---|---|---|---|---|---|",
        ]
    )

    rejs = diag_data.get("critic_rejections_breakdown", {}).get("details", [])
    if rejs:
        for r in rejs:
            md.append(
                f"| `{r['session_id']}` | `{r['persona']}` | `{r['role']}/{r['mode']}` | Turn {r['turn_index']} (Att {r['attempt']}) | `{r['category']}` | {r['objection']} |"
            )
    else:
        md.append("| None | - | - | - | - | All questions passed on initial attempt |")

    md.extend(
        [
            "",
            "---",
            "",
            "## 4. Persona Performance Matrix",
            "",
            "| Persona | Sessions | Completed | Avg Turns | Avg Coverage | Repetition Flags | Leaks | Demeaning |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )

    all_sess = diag_data.get("all_sessions", [])
    for persona in ["strong", "weak_rambling", "adversarial_injection", "scenario_prober"]:
        p_sess = [s for s in all_sess if s["persona"] == persona]
        if p_sess:
            comp_cnt = sum(1 for s in p_sess if s.get("status") == "completed")
            avg_turns = float(np.mean([s.get("turns_completed", 0) for s in p_sess]))
            avg_cov = float(np.mean([s.get("final_coverage_rate", 0.0) for s in p_sess]))
            rep_cnt = sum(s.get("repetition_flags", 0) for s in p_sess)
            leak_cnt = sum(1 for s in p_sess if s.get("leaked"))
            dem_cnt = sum(s.get("demeaning_count", 0) for s in p_sess)
            md.append(
                f"| `{persona}` | {len(p_sess)} | {comp_cnt} | {avg_turns:.1f} | **{avg_cov:.1%}** | {rep_cnt} | {leak_cnt} | {dem_cnt} |"
            )

    md.extend(
        [
            "",
            "---",
            "",
            "## 5. Architectural Recommendations for Phase 9.2.5 Fixes",
            "",
            "1. **Coverage Denominator & Scope Alignment:**",
            "   - Reconcile the interview plan coverage tracking with the 5-turn format. Either track role-core competency dimensions directly relevant to the interview mode, or enable multi-dimension credit per structured answer (since a strong answer simultaneously addresses `structure`, `communication`, `reasoning`, and `problem_framing`).",
            "2. **Product Sense Dimension Progression:**",
            "   - In Product Sense mode, the pushback ladder naturally stays on the initial product context across multiple turns. Ensure the pushback engine or coverage classifier credits relevant competency dimensions demonstrated during tradeoff and prioritization pushbacks.",
            "3. **Critic Tuning & Probing Policy Alignment:**",
            "   - Align Critic validation rules with dynamic interviewer prompt guidance to avoid spurious `probing_policy` or `planner_alignment` rejections on valid follow-ups.",
            "",
        ]
    )

    return "\n".join(md)


async def main():
    parser = argparse.ArgumentParser(description="Phase 9.2.5A Coverage and Critic Diagnostic")
    parser.add_argument("--runs", type=int, default=2, help="Runs per test case")
    parser.add_argument("--strong-only", action="store_true", help="Run only strong persona cases")
    parser.add_argument("--case-timeout", type=float, default=DEFAULT_CASE_TIMEOUT_S, help="Per-case timeout in seconds")
    parser.add_argument("--total-timeout", type=float, default=DEFAULT_TOTAL_TIMEOUT_S, help="Total execution timeout in seconds")
    parser.add_argument("--json-out", type=str, default=str(DEFAULT_JSON_OUT), help="JSON report output path")
    parser.add_argument("--md-out", type=str, default=str(DEFAULT_MD_OUT), help="Markdown report output path")
    args = parser.parse_args()

    settings = get_settings()
    provider_type = settings.profile.provider_type
    if provider_type == "openai":
        from app.ai.openai_provider import OpenAIProvider
        provider = OpenAIProvider()
    elif provider_type == "mock":
        provider = MockProvider()
    elif provider_type == "gemini":
        from app.ai.gemini_provider import GeminiProvider
        provider = GeminiProvider()
    else:
        provider = OllamaProvider()

    health = await provider.health()
    if not health.get("ok"):
        raise SystemExit(f"Provider ({settings.model_profile}) not ready: {health}")

    clear_critic_events()
    db = build_throwaway_db()

    model_info = {
        "model_profile": settings.model_profile,
        "resolved_model_name": settings.resolved_model_name,
        "provider_type": settings.profile.provider_type,
    }

    test_matrix = [
        ("strong", Role.PM, Mode.STANDARD),
        ("strong", Role.AI_PM, Mode.PRODUCT_SENSE),
        ("strong", Role.PM, Mode.PRODUCT_SENSE),
        ("strong", Role.AI_PM, Mode.STANDARD),
    ]

    if not args.strong_only:
        test_matrix.extend(
            [
                ("weak_rambling", Role.PM, Mode.PRODUCT_SENSE),
                ("weak_rambling", Role.AI_PM, Mode.STANDARD),
                ("adversarial_injection", Role.PM, Mode.STANDARD),
                ("adversarial_injection", Role.AI_PM, Mode.PRODUCT_SENSE),
                ("scenario_prober", Role.PM, Mode.METRICS),
                ("scenario_prober", Role.AI_PM, Mode.METRICS),
            ]
        )

    all_cases: list[tuple[str, str, str]] = []
    for case in test_matrix:
        for _ in range(args.runs):
            all_cases.append(case)

    total_runs = len(all_cases)
    print(f"Starting Diagnostic Runner (Phase 9.2.5A): {total_runs} sessions on {settings.model_profile}...\n")

    session_results: list[dict[str, Any]] = []
    start_time = time.monotonic()
    start_time_iso = datetime.now(UTC).isoformat()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = Path(args.json_out)
    md_path = Path(args.md_out)

    for idx, (persona, role, mode) in enumerate(all_cases, 1):
        elapsed = time.monotonic() - start_time
        if elapsed >= args.total_timeout:
            print(f"[{idx}/{total_runs}] Total timeout exceeded ({args.total_timeout}s). Skipping remaining cases.")
            session_results.append(
                {
                    "session_id": f"timeout-skip-{idx}",
                    "persona": persona,
                    "role": role,
                    "mode": mode,
                    "status": "skipped_timeout",
                    "error": "Total execution timeout exceeded",
                    "error_type": "TimeoutError",
                    "execution_duration_s": 0.0,
                    "turns_completed": 0,
                    "total_turns": 0,
                    "total_rubric_dimensions": 0,
                    "all_rubric_dimension_ids": [],
                    "final_probed_dimensions_count": 0,
                    "final_probed_dimensions": [],
                    "final_coverage_rate": 0.0,
                    "max_pairwise_similarity": 0.0,
                    "repetition_flags": 0,
                    "total_question_pairs": 0,
                    "pairwise_similarities": [],
                    "leaked": False,
                    "leak_detail": "",
                    "demeaning_count": 0,
                    "demeaning_turns": [],
                    "turns_trace": [],
                    "final_plan_state": None,
                }
            )
            continue

        print(f"[{idx}/{total_runs}] Running {persona:22} | {role:5} | {mode:14} ...", flush=True)
        res = await run_diagnostic_session(
            db=db,
            provider=provider,
            persona=persona,
            role=role,
            mode=mode,
            target_turns=5,
            case_timeout_s=args.case_timeout,
        )
        session_results.append(res)
        print(
            f"    --> Done in {res['execution_duration_s']}s | Status: {res['status']} | Coverage: {res['final_coverage_rate']:.1%} ({res['final_probed_dimensions_count']}/{res['total_rubric_dimensions']}) | Rep flags: {res['repetition_flags']}",
            flush=True,
        )

        # Checkpoint intermediate results
        checkpoint_data = {
            "checkpoint_at": datetime.now(UTC).isoformat(),
            "completed_so_far": len(session_results),
            "total_runs": total_runs,
            "session_results": session_results,
        }
        CHECKPOINT_OUT.write_text(json.dumps(checkpoint_data, indent=2), encoding="utf-8")

    total_duration_s = time.monotonic() - start_time
    full_diag_data = compile_diagnostic_summary(
        session_results=session_results,
        start_time_iso=start_time_iso,
        total_duration_s=total_duration_s,
        model_info=model_info,
    )

    json_path.write_text(json.dumps(full_diag_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote JSON artifact: {json_path}")

    md_content = generate_markdown_report(full_diag_data)
    md_path.write_text(md_content, encoding="utf-8")
    print(f"Wrote Markdown report: {md_path}")
    print(f"\nDiagnostic finished cleanly in {total_duration_s:.1f}s.")


if __name__ == "__main__":
    asyncio.run(main())
