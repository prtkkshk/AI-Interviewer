from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.orm import Session, object_session

from app.ai.provider import LLMProvider
from app.db import get_db
from app.deps import current_user_id, get_provider
from app.models.evaluation import EvaluationJob, EvaluationResult, GuardrailFlag
from app.models.session import InterviewSession
from app.schemas import (
    CreateSessionRequest,
    PublicTranscript,
    SessionOut,
    SubmitAnswerRequest,
    SubmitAnswerResponse,
    TurnOut,
)
from app.schemas.feedback import FeedbackCreate, FeedbackResponse
from app.services import feedback_service, session_service
from app.services.evaluation_service import (
    run_evaluation_pipeline_background,
)
from app.services.scenario_service import get_scenario

limiter = Limiter(key_func=get_remote_address)
router = APIRouter(prefix="/api/sessions", tags=["sessions"])


class EvaluationJobStatus(BaseModel):
    status: str
    progress: int
    error: str | None


class GuardrailFlagOut(BaseModel):
    type: str
    severity: str
    message: str
    advice: str


class EvaluationReportResponse(BaseModel):
    status: str
    progress: int
    results: list[dict]
    guardrails: list[GuardrailFlagOut] = []


class SessionHistoryItem(BaseModel):
    id: str
    role: str
    mode: str
    status: str
    evaluation_status: str | None = None
    target_turns: int
    answered_count: int
    started_at: datetime | None = None
    ended_at: datetime | None = None


class SessionHistoryResponse(BaseModel):
    items: list[SessionHistoryItem]


def _guardrail_copy(flag_type: str, detail: dict) -> tuple[str, str]:
    """Candidate-facing wording for a GuardrailFlag (Phase 10 review surface).

    Only flags with shown_to_user=True ever reach the caller of this function -- internal-only
    flags (evidence_unverified, dimension_scoring_error, injection_attempt) stay out of the
    candidate's report and are for QA/eval reporting instead (design.md s8).
    """
    if flag_type == "contradiction":
        claim = detail.get("claim") or "a claim from your resume"
        metric = detail.get("metric") or ""
        suffix = f" ({metric})" if metric else ""
        return (
            f'Your answer didn\'t fully back up the resume claim "{claim}"{suffix}.',
            (
                "Have the specifics ready: how you measured it, over what period, "
                "and what drove the number."
            ),
        )
    if flag_type == "cost_cap_reached":
        return (
            "Session reached the allocated resource limit and was wrapped up gracefully.",
            "All completed questions have been recorded and are eligible for evaluation.",
        )
    return (flag_type.replace("_", " ").capitalize() + ".", "")


def _to_out(session: object) -> SessionOut:
    """Serialization goes through PublicTranscript, so hidden state has no path to the wire."""
    transcript = PublicTranscript.from_session(session)  # type: ignore[arg-type]
    turns = sorted(session.turns, key=lambda t: t.index)  # type: ignore[attr-defined]
    answered = transcript.answered_count()

    revealed_findings = []
    mode = getattr(session, "mode", None)
    if mode == "metrics":
        state_row = getattr(session, "state", None)
        if state_row and state_row.scenario_state:
            db = object_session(session)
            if db:
                scenario_id = state_row.scenario_state.get("scenario_id")
                scenario = get_scenario(db, scenario_id, transcript.role)
                if scenario:
                    revealed_ids = state_row.scenario_state.get("revealed_clues", [])
                    for clue in scenario.clues:
                        if clue["id"] in revealed_ids:
                            revealed_findings.append(clue["reveal"])

    return SessionOut(
        id=transcript.session_id,
        role=transcript.role,
        mode=transcript.mode,
        status=session.status,  # type: ignore[attr-defined]
        target_turns=transcript.target_turns,
        answered_count=answered,
        current_index=answered,
        model_name=session.model_name,  # type: ignore[attr-defined]
        created_at=session.created_at,  # type: ignore[attr-defined]
        started_at=getattr(session, "started_at", None),
        ended_at=session.ended_at,  # type: ignore[attr-defined]
        revealed_findings=revealed_findings,
        depth=getattr(session, "depth", None),
        difficulty_label=getattr(session, "difficulty_label", None),
        modality=getattr(session, "modality", None),
        target_duration_minutes=getattr(session, "target_duration_min", None),
        max_turns=getattr(session, "safety_max_turns", None),
        status_message=(
            f"Turn {answered + 1}"
            if getattr(session, "status", None) == "in_progress"
            else "Interview complete"
            if getattr(session, "status", None) == "completed"
            else ""
        ),
        total_turns_completed=answered,
        termination_reason=getattr(session, "termination_reason", None),
        turns=[
            TurnOut(
                id=t.id,
                index=t.index,
                turn_type=t.turn_type,
                question_text=t.question_text,
                answer_text=t.answer_text,
                asked_at=t.asked_at,
                answered_at=t.answered_at,
            )
            for t in turns
        ],
    )


@router.post("", response_model=SessionOut, response_model_exclude_none=True, status_code=201)
async def create_session(
    payload: CreateSessionRequest,
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
    provider: LLMProvider = Depends(get_provider),
) -> SessionOut:
    session = await session_service.create_session(
        db,
        provider,
        user_id=user_id,
        role=payload.role,
        mode=payload.mode,
        profile_id=payload.profile_id,
        target_turns=payload.target_turns,
    )
    return _to_out(session)


@router.get("/{session_id}", response_model=SessionOut, response_model_exclude_none=True)
def get_session(
    session_id: str,
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> SessionOut:
    return _to_out(session_service.get_session(db, session_id=session_id, user_id=user_id))


@router.delete("/{session_id}")
def delete_session(
    session_id: str,
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> dict[str, str]:
    """Permanently delete one of the caller's own sessions and all its data.

    Works for both V1 and V2 sessions — they are the same ``interview_sessions``
    row. Returns a small JSON body (not 204) so the frontend fetch wrapper can
    parse the response uniformly.
    """
    session_service.delete_session(db, session_id=session_id, user_id=user_id)
    return {"deleted": session_id}


@router.post("/{session_id}/turns", response_model=SubmitAnswerResponse)
@limiter.limit("30/minute")
async def submit_answer(
    request: Request,
    session_id: str,
    payload: SubmitAnswerRequest,
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
    provider: LLMProvider = Depends(get_provider),
) -> SubmitAnswerResponse:
    result = await session_service.submit_answer(
        db,
        provider,
        session_id=session_id,
        user_id=user_id,
        answer_text=payload.answer_text,
    )
    out = _to_out(result.session)
    next_turn = next((t for t in out.turns if t.answer_text is None), None)
    return SubmitAnswerResponse(session=out, next_turn=next_turn, finished=result.finished)


@router.post("/{session_id}/complete", response_model=SessionOut)
def complete_session(
    session_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
    provider: LLMProvider = Depends(get_provider),
) -> SessionOut:
    session = session_service.complete_session(db, session_id=session_id, user_id=user_id)

    # Enqueue evaluation job
    existing_job = db.query(EvaluationJob).filter_by(session_id=session_id, user_id=user_id).first()
    if not existing_job:
        job = EvaluationJob(session_id=session_id, user_id=user_id)
        db.add(job)
        db.commit()

        background_tasks.add_task(run_evaluation_pipeline_background, session_id, user_id, provider)

    return _to_out(session)


@router.get("/{session_id}/evaluation", response_model=EvaluationReportResponse)
def get_evaluation(
    session_id: str,
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> EvaluationReportResponse:
    job = db.query(EvaluationJob).filter_by(session_id=session_id, user_id=user_id).first()

    if not job:
        raise HTTPException(status_code=404, detail="Evaluation job not found")

    results = []
    guardrails = []
    if job.status == "succeeded":
        results = db.query(EvaluationResult).filter_by(session_id=session_id, user_id=user_id).all()
        flags = (
            db.query(GuardrailFlag)
            .filter_by(session_id=session_id, user_id=user_id, shown_to_user=True)
            .all()
        )
        for f in flags:
            message, advice = _guardrail_copy(f.type, f.detail or {})
            guardrails.append(
                GuardrailFlagOut(type=f.type, severity=f.severity, message=message, advice=advice)
            )

    return EvaluationReportResponse(
        status=job.status,
        progress=job.progress,
        results=[
            {
                "dimension": r.dimension,
                "score": r.score,
                "confidence": r.confidence,
                "abstained": r.abstained,
                "rationale": r.rationale,
                "evidence": r.evidence,
            }
            for r in results
        ],
        guardrails=guardrails,
    )


@router.get("", response_model=SessionHistoryResponse)
def get_sessions(
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> SessionHistoryResponse:
    sessions_db = (
        db.query(InterviewSession)
        .filter_by(user_id=user_id)
        .order_by(InterviewSession.created_at.desc())
        .all()
    )

    # `InterviewSession.status` (created/in_progress/completed/abandoned) and
    # `EvaluationJob.status` (queued/running/succeeded/failed) are two different
    # vocabularies on two different tables — fetch the job status separately
    # rather than conflating them, so the frontend can tell "session finished"
    # from "evaluation finished".
    job_status_by_session: dict[str, str] = {}
    session_ids = [s.id for s in sessions_db]
    if session_ids:
        jobs = (
            db.query(EvaluationJob)
            .filter(EvaluationJob.user_id == user_id, EvaluationJob.session_id.in_(session_ids))
            .all()
        )
        for job in jobs:
            if job.session_id:
                job_status_by_session[job.session_id] = job.status

    items = []
    for s in sessions_db:
        t = PublicTranscript.from_session(s)
        items.append(
            SessionHistoryItem(
                id=s.id,
                role=t.role,
                mode=t.mode,
                status=s.status,
                evaluation_status=job_status_by_session.get(s.id),
                target_turns=t.target_turns,
                answered_count=t.answered_count(),
                started_at=s.started_at,
                ended_at=s.ended_at,
            )
        )
    return SessionHistoryResponse(items=items)


@router.post("/{session_id}/feedback", response_model=FeedbackResponse, status_code=201)
def submit_feedback(
    session_id: str,
    feedback_in: FeedbackCreate,
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> FeedbackResponse:
    submission = feedback_service.create_feedback(
        db, user_id=user_id, session_id=session_id, data=feedback_in
    )
    return FeedbackResponse.model_validate(submission)


@router.get("/{session_id}/feedback", response_model=FeedbackResponse)
def get_feedback(
    session_id: str,
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> FeedbackResponse:
    submission = feedback_service.get_feedback_for_session(
        db, user_id=user_id, session_id=session_id
    )
    if not submission:
        raise HTTPException(status_code=404, detail="Feedback not found")
    return FeedbackResponse.model_validate(submission)
