from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from sqlalchemy.orm import Session

try:
    from langsmith import traceable as _langsmith_traceable
except ImportError:  # pragma: no cover
    _langsmith_traceable = None  # type: ignore[assignment,misc]

from app.ai.evaluator import BatchedDimensionEvaluation, Evaluator, run_contradiction_pass
from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, active_session_id, instrumented_call
from app.ai.sanitize import UNTRUSTED_DATA_RULE, wrap_untrusted
from app.ai.verification import process_dimension_evidence
from app.db import utcnow
from app.models.evaluation import CompetencySnapshot, EvaluationJob, EvaluationResult, GuardrailFlag
from app.models.session import InterviewSession
from app.schemas.evaluation import DimensionScore, EvidenceItem
from app.schemas.transcript import PublicTranscript

logger = logging.getLogger(__name__)


class OffTopicOutput(BaseModel):
    is_off_topic: bool
    reason: str = ""


class EmptyOffTopicClassifier:
    def __init__(self, provider: LLMProvider, seed: int | None = None):
        self.provider = provider
        self.seed = seed

    async def is_off_topic(self, question: str, answer: str) -> bool:
        if len(answer.strip()) < 15:
            return True
        prompt_tmpl = load_prompt("classifier_off_topic")
        prompt = prompt_tmpl.render(
            untrusted_data_rule=UNTRUSTED_DATA_RULE,
            question=question,
            answer=wrap_untrusted(answer, "answer"),
        )
        msg = Message(role="user", content=prompt)
        try:
            res = await instrumented_call(
                self.provider,
                "classifier_off_topic",
                prompt_tmpl.version,
                [msg],
                temperature=prompt_tmpl.temperature or 0.0,
                json_schema=OffTopicOutput,
                seed=self.seed,
            )
            try:
                out = OffTopicOutput.model_validate_json(res.text)
                return out.is_off_topic
            except Exception:
                text = res.text.strip().lower()
                return "true" in text or text.startswith("yes")
        except Exception:
            return False


def load_rubric(role: str) -> dict[str, dict]:
    """Loads dimensions for a given role by reading YAMLs."""
    rubric_dir = Path(__file__).resolve().parent.parent / "content" / "rubrics"
    dimensions = {}

    # Load universal
    universal_path = rubric_dir / "universal.yaml"
    if universal_path.exists():
        data = yaml.safe_load(universal_path.read_text(encoding="utf-8")) or {}
        for dim in data.get("dimensions", []):
            dimensions[dim["name"]] = dim

    # Load role specific
    role_path = rubric_dir / f"{role}.yaml"
    if role_path.exists():
        data = yaml.safe_load(role_path.read_text(encoding="utf-8")) or {}
        for dim in data.get("dimensions", []):
            dimensions[dim["name"]] = dim

    return dimensions


def load_rubric_batches(role: str) -> tuple[list[dict], list[dict]]:
    """Loads dimensions for a given role split into universal and role-specific batches."""
    rubric_dir = Path(__file__).resolve().parent.parent / "content" / "rubrics"
    universal_dims: list[dict] = []
    role_dims: list[dict] = []

    universal_path = rubric_dir / "universal.yaml"
    if universal_path.exists():
        data = yaml.safe_load(universal_path.read_text(encoding="utf-8")) or {}
        universal_dims = data.get("dimensions", [])

    role_path = rubric_dir / f"{role}.yaml"
    if role_path.exists():
        data = yaml.safe_load(role_path.read_text(encoding="utf-8")) or {}
        role_dims = data.get("dimensions", [])

    return universal_dims, role_dims


def _filter_evaluation_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """LangSmith process_inputs: redact DB session and provider, keep IDs only."""
    if not isinstance(inputs, dict):
        return {}
    return {"session_id": inputs.get("session_id"), "seed": inputs.get("seed")}


async def _run_evaluation_pipeline_impl(
    session_id: str,
    user_id: str,
    db: Session,
    provider: LLMProvider,
    seed: int | None = None,
) -> None:
    """``seed`` is None in production; the consistency harness (Phase 10,
    scripts/eval_consistency.py) pins it so repeated runs of the same transcript
    are comparable (design.md s8.4)."""
    job = db.query(EvaluationJob).filter_by(session_id=session_id, user_id=user_id).first()
    if not job:
        return

    job.status = "running"
    job.started_at = utcnow()
    db.commit()

    active_session_id.set(session_id)

    try:
        # 1. build PublicTranscript
        interview = db.query(InterviewSession).filter_by(id=session_id, user_id=user_id).first()
        if not interview:
            raise ValueError("Session not found")

        transcript = PublicTranscript.from_session(interview)

        # Integrity guard (runtime-audit GROUP E / BUG-E3): every answered turn
        # must carry the question it answered. A blank question on an answered
        # turn means the turn model regressed to the pre-GROUP-E shape and the
        # evaluator would score answers against an empty prompt.
        _blank_q_answered = [
            t.index for t in transcript.turns if t.answer and not (t.question or "").strip()
        ]
        if _blank_q_answered:
            logger.warning(
                "Evaluation transcript for session %s has answered turns with a "
                "blank question (indices=%s); question/answer pairing may be corrupt.",
                session_id,
                _blank_q_answered,
            )

        # Load rubric batches (universal + role-specific, design-v2.md s5.2)
        universal_dims, role_dims = load_rubric_batches(interview.role)
        all_dims_list = universal_dims + role_dims
        dimensions = {d["name"]: d for d in all_dims_list}

        # Release the read transaction so SQLite locks are not held across long async LLM calls
        db.rollback()

        evaluator = Evaluator(provider, seed=seed)
        off_topic_classifier = EmptyOffTopicClassifier(provider, seed=seed)

        # 2. empty/off-topic pre-pass per turn
        abstained_turns = set()
        for turn in transcript.turns:
            if not turn.answer or await off_topic_classifier.is_off_topic(
                turn.question, turn.answer
            ):
                abstained_turns.add(turn.turn_id)

        # If all turns are abstained, mark whole transcript as such
        all_abstained = (
            len(abstained_turns)
            == len(
                [t for t in transcript.turns if t.turn_type in ("main", "follow_up", "pushback")]
            )
            and len(abstained_turns) > 0
        )

        star_completeness_report = ""
        if interview.mode == "behavioral" and not all_abstained:
            star_completeness_report = await evaluator.evaluate_star_completeness(transcript)

        results = []

        if all_abstained:
            for dim_name in dimensions:
                results.append(
                    EvaluationResult(
                        session_id=session_id,
                        user_id=user_id,
                        dimension=dim_name,
                        score=None,
                        confidence="low",
                        abstained=True,
                        rationale=(
                            "The candidate provided empty or completely off-topic "
                            "answers to all questions."
                        ),
                        evidence=[],
                        model_name=interview.model_name,
                    )
                )
        else:
            # 3. & 4. Batched Scoring & Evidence Extraction (2 calls: Universal + Role-Specific)
            eval_items = []

            # Batch 1: Universal dimensions
            if universal_dims:
                try:
                    u_evals = await evaluator.evaluate_dimensions_batch(
                        transcript=transcript,
                        dimensions=universal_dims,
                        extra_context=(
                            f"STAR Completeness Report:\n{star_completeness_report}"
                            if star_completeness_report
                            else ""
                        ),
                    )
                    eval_items.extend(u_evals)
                except Exception:
                    logger.exception("Universal dimension batch evaluation failed")
                    for d in universal_dims:
                        eval_items.append(
                            BatchedDimensionEvaluation(
                                dimension=d["name"],
                                score=None,
                                abstained=True,
                                rationale="Batch scoring error; abstained.",
                                evidence=[],
                            )
                        )
                        flag = GuardrailFlag(
                            session_id=session_id,
                            user_id=user_id,
                            type="dimension_scoring_error",
                            severity="warning",
                            detail={
                                "dimension": d["name"],
                                "note": "LLM call failed; dimension abstained.",
                            },
                            shown_to_user=False,
                        )
                        db.add(flag)

            job.progress = 50
            db.commit()

            # Batch 2: Role-specific dimensions
            if role_dims:
                try:
                    r_evals = await evaluator.evaluate_dimensions_batch(
                        transcript=transcript,
                        dimensions=role_dims,
                    )
                    eval_items.extend(r_evals)
                except Exception:
                    logger.exception("Role dimension batch evaluation failed")
                    for d in role_dims:
                        eval_items.append(
                            BatchedDimensionEvaluation(
                                dimension=d["name"],
                                score=None,
                                abstained=True,
                                rationale="Batch scoring error; abstained.",
                                evidence=[],
                            )
                        )
                        flag = GuardrailFlag(
                            session_id=session_id,
                            user_id=user_id,
                            type="dimension_scoring_error",
                            severity="warning",
                            detail={
                                "dimension": d["name"],
                                "note": "LLM call failed; dimension abstained.",
                            },
                            shown_to_user=False,
                        )
                        db.add(flag)

            job.progress = 85
            db.commit()

            all_dims_dict = {d["name"]: d for d in (universal_dims + role_dims)}
            eval_map = {e.dimension.strip().lower(): e for e in eval_items}

            # 5. & 6. Verify evidence and assign confidence per dimension
            for dim_name in dimensions:
                matched_eval = eval_map.get(dim_name.strip().lower())
                if matched_eval is None:
                    # Try single-dimension evaluation fallback before recording error
                    dim_info = all_dims_dict.get(dim_name)
                    if dim_info:
                        logger.warning("Dimension %r omitted from batch output; attempting single-dimension fallback", dim_name)
                        try:
                            score_out, ev_out = await evaluator.evaluate_dimension(
                                transcript=transcript,
                                dimension_name=dim_name,
                                rubric_definition=dim_info.get("definition", ""),
                                anchors=dim_info.get("anchors", {}),
                            )
                            matched_eval = BatchedDimensionEvaluation(
                                dimension=dim_name,
                                score=score_out.score,
                                abstained=score_out.abstained,
                                rationale=score_out.rationale,
                                evidence=ev_out.evidence,
                            )
                        except Exception as fallback_exc:
                            logger.error("Fallback single-dimension evaluation failed for %r: %s", dim_name, fallback_exc)

                if matched_eval is not None:
                    item = matched_eval
                    dim_score = DimensionScore(
                        dimension=dim_name,
                        score=item.score,
                        confidence="high" if not item.abstained else "low",
                        abstained=item.abstained,
                        rationale=item.rationale,
                        evidence=[
                            EvidenceItem(quote=e.quote, turn_id=e.turn_id) for e in item.evidence
                        ],
                    )

                    # Evidence verification against public transcript
                    dim_score, dropped_any = process_dimension_evidence(
                        dimension=dim_score,
                        transcript=transcript,
                        extracted_quotes=[e.model_dump() for e in dim_score.evidence],
                    )

                    if dropped_any:
                        flag = GuardrailFlag(
                            session_id=session_id,
                            user_id=user_id,
                            type="evidence_unverified",
                            severity="info",
                            detail={
                                "dimension": dim_name,
                                "note": (
                                    "Some extracted quotes were not exact matches and were dropped."
                                ),
                            },
                            shown_to_user=False,
                        )
                        db.add(flag)

                    results.append(
                        EvaluationResult(
                            session_id=session_id,
                            user_id=user_id,
                            dimension=dim_name,
                            score=dim_score.score,
                            confidence=dim_score.confidence,
                            abstained=dim_score.abstained,
                            rationale=dim_score.rationale,
                            evidence=[e.model_dump() for e in dim_score.evidence],
                            model_name=interview.model_name,
                        )
                    )
                else:
                    # Model omitted a dimension and fallback failed
                    logger.warning("Dimension %r omitted from batch output and fallback failed; abstaining", dim_name)
                    results.append(
                        EvaluationResult(
                            session_id=session_id,
                            user_id=user_id,
                            dimension=dim_name,
                            score=None,
                            confidence="low",
                            abstained=True,
                            rationale=(
                                "The evaluator did not produce an assessment for this dimension "
                                "and abstained rather than guess."
                            ),
                            evidence=[],
                            model_name=interview.model_name,
                        )
                    )
                    flag = GuardrailFlag(
                        session_id=session_id,
                        user_id=user_id,
                        type="dimension_scoring_error",
                        severity="warning",
                        detail={
                            "dimension": dim_name,
                            "note": (
                                "LLM output omitted dimension from batched schema; "
                                "dimension abstained."
                            ),
                        },
                        shown_to_user=False,
                    )
                    db.add(flag)

        # 7. Contradiction pass (design.md s8.1). Resume metric claims the candidate's own
        # answers don't back up -- info severity, shown to the candidate as a neutral "worth
        # being ready for" note, and NEVER a score penalty. A failure here abstains the pass
        # (no flags), same abstain-not-fabricate posture as everything else in this pipeline;
        # it must not take down an otherwise-successful evaluation job.
        if not all_abstained:
            try:
                contradiction_hits = await run_contradiction_pass(evaluator, transcript)
            except Exception:
                logger.exception("Contradiction pass failed; skipping")
                contradiction_hits = []
            for hit in contradiction_hits:
                db.add(
                    GuardrailFlag(
                        session_id=session_id,
                        user_id=user_id,
                        turn_id=hit["turn_id"],
                        type="contradiction",
                        severity="info",
                        detail={
                            "claim": hit["claim"],
                            "metric": hit["metric"],
                            "reason": hit["reason"],
                            "quote": hit["quote"],
                        },
                        shown_to_user=True,
                    )
                )

        # 8. persist EvaluationResult rows
        for res in results:
            db.add(res)

        # 9. write CompetencySnapshot rows (Phase 9)
        for res in results:
            if not res.abstained and res.score is not None:
                snap = CompetencySnapshot(
                    user_id=user_id,
                    role=interview.role,
                    competency=res.dimension,
                    score=res.score,
                    session_id=session_id,
                )
                db.add(snap)

        # 10. job -> succeeded
        job.progress = 100
        job.status = "succeeded"
        job.finished_at = utcnow()
        db.commit()

    except Exception as e:
        logger.exception("Evaluation failed")
        job.status = "failed"
        job.error = str(e)
        job.finished_at = utcnow()
        db.commit()


# Apply @traceable when langsmith is available and tracing is enabled.
if _langsmith_traceable is not None:
    run_evaluation_pipeline = _langsmith_traceable(  # type: ignore[misc]
        name="evaluation_pipeline",
        run_type="chain",
        process_inputs=_filter_evaluation_inputs,
    )(_run_evaluation_pipeline_impl)
else:  # pragma: no cover
    run_evaluation_pipeline = _run_evaluation_pipeline_impl  # type: ignore[assignment]


async def run_evaluation_pipeline_background(
    session_id: str,
    user_id: str,
    provider: LLMProvider | None = None,
    seed: int | None = None,
    db_factory: Any = None,
) -> None:
    """Entrypoint for background evaluation jobs.

    Creates and manages its own DB session lifecycle so it does not rely on a
    closed request-scoped session.
    """
    from app.db import SessionLocal, get_db
    from app.deps import get_provider
    from app.main import app

    should_close = True
    if db_factory is not None:
        db = db_factory()
    elif get_db in getattr(app, "dependency_overrides", {}):
        db = app.dependency_overrides[get_db]()
        should_close = False
    else:
        db = SessionLocal()

    try:
        p = provider or get_provider()
        await run_evaluation_pipeline(session_id, user_id, db, p, seed=seed)
    finally:
        if should_close:
            db.close()


