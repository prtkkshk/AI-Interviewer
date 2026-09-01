"""User data export service.

Demonstrates PRD s10 data ownership stance: users can download their complete
data graph (profile, resumes, sessions, turns, evaluations, competency history) as JSON.
Framework-free and explicitly scoped by user_id.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.models.evaluation import CompetencySnapshot, EvaluationJob, EvaluationResult, GuardrailFlag
from app.models.feedback import FeedbackSubmission
from app.models.profile import CandidateProfile
from app.models.session import InterviewSession
from app.models.user import User


def export_user_data(db: Session, *, user_id: str) -> dict[str, Any]:
    """Assemble all data owned by *user_id* into a portable JSON-serializable dictionary."""
    user = db.get(User, user_id)
    user_data = None
    if user:
        user_data = {
            "id": user.id,
            "email": user.email,
            "display_name": user.display_name,
            "target_roles": user.target_roles,
            "created_at": user.created_at.isoformat() if user.created_at else None,
        }

    # Profiles & revisions
    profiles_db = (
        db.query(CandidateProfile)
        .filter(CandidateProfile.user_id == user_id)
        .order_by(CandidateProfile.created_at.desc())
        .all()
    )
    profiles = []
    for p in profiles_db:
        revisions = [
            {
                "id": rev.id,
                "version": rev.version,
                "structured_profile": rev.structured_profile,
                "edited_by": rev.edited_by,
                "created_at": rev.created_at.isoformat() if rev.created_at else None,
            }
            for rev in sorted(p.revisions, key=lambda r: r.version)
        ]
        profiles.append(
            {
                "id": p.id,
                "raw_resume_text": p.raw_resume_text,
                "raw_jd_text": p.raw_jd_text,
                "structured_profile": p.structured_profile,
                "is_approved": p.is_approved,
                "version": p.version,
                "created_at": p.created_at.isoformat() if p.created_at else None,
                "updated_at": p.updated_at.isoformat() if p.updated_at else None,
                "revisions": revisions,
            }
        )

    # Sessions, turns, evaluation jobs & results, guardrail flags
    sessions_db = (
        db.query(InterviewSession)
        .filter(InterviewSession.user_id == user_id)
        .order_by(InterviewSession.created_at.desc())
        .all()
    )
    sessions = []
    for s in sessions_db:
        turns = [
            {
                "id": t.id,
                "index": t.index,
                "turn_type": t.turn_type,
                "question_id": t.question_id,
                "scenario_id": t.scenario_id,
                "question_text": t.question_text,
                "answer_text": t.answer_text,
                "asked_at": t.asked_at.isoformat() if t.asked_at else None,
                "answered_at": t.answered_at.isoformat() if t.answered_at else None,
                "latency_ms": t.latency_ms,
            }
            for t in sorted(s.turns, key=lambda t: t.index)
        ]

        jobs_db = (
            db.query(EvaluationJob)
            .filter(EvaluationJob.session_id == s.id, EvaluationJob.user_id == user_id)
            .all()
        )
        jobs = [
            {
                "id": j.id,
                "status": j.status,
                "progress": j.progress,
                "error": j.error,
                "started_at": j.started_at.isoformat() if j.started_at else None,
                "finished_at": j.finished_at.isoformat() if j.finished_at else None,
                "created_at": j.created_at.isoformat() if j.created_at else None,
            }
            for j in jobs_db
        ]

        results_db = (
            db.query(EvaluationResult)
            .filter(EvaluationResult.session_id == s.id, EvaluationResult.user_id == user_id)
            .all()
        )
        results = [
            {
                "id": r.id,
                "turn_id": r.turn_id,
                "dimension": r.dimension,
                "score": r.score,
                "confidence": r.confidence,
                "abstained": r.abstained,
                "rationale": r.rationale,
                "evidence": r.evidence,
                "model_name": r.model_name,
                "prompt_version": r.prompt_version,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in results_db
        ]

        flags_db = (
            db.query(GuardrailFlag)
            .filter(GuardrailFlag.session_id == s.id, GuardrailFlag.user_id == user_id)
            .all()
        )
        flags = [
            {
                "id": f.id,
                "turn_id": f.turn_id,
                "type": f.type,
                "severity": f.severity,
                "detail": f.detail,
                "shown_to_user": f.shown_to_user,
                "created_at": f.created_at.isoformat() if f.created_at else None,
            }
            for f in flags_db
        ]

        feedback_db = (
            db.query(FeedbackSubmission)
            .filter(FeedbackSubmission.session_id == s.id, FeedbackSubmission.user_id == user_id)
            .first()
        )
        feedback = (
            {
                "id": feedback_db.id,
                "rating": feedback_db.rating,
                "harder_than_chatgpt": feedback_db.harder_than_chatgpt,
                "free_text": feedback_db.free_text,
                "created_at": (
                    feedback_db.created_at.isoformat() if feedback_db.created_at else None
                ),
            }
            if feedback_db
            else None
        )

        sessions.append(
            {
                "id": s.id,
                "role": s.role,
                "mode": s.mode,
                "status": s.status,
                "profile_snapshot": s.profile_snapshot,
                "target_turns": s.target_turns,
                "model_profile": s.model_profile,
                "model_name": s.model_name,
                "created_at": s.created_at.isoformat() if s.created_at else None,
                "started_at": s.started_at.isoformat() if s.started_at else None,
                "ended_at": s.ended_at.isoformat() if s.ended_at else None,
                "turns": turns,
                "evaluation_jobs": jobs,
                "evaluation_results": results,
                "guardrail_flags": flags,
                "feedback": feedback,
            }
        )

    # Competency Snapshots
    snapshots_db = (
        db.query(CompetencySnapshot)
        .filter(CompetencySnapshot.user_id == user_id)
        .order_by(CompetencySnapshot.created_at.asc())
        .all()
    )
    competencies = [
        {
            "id": snap.id,
            "role": snap.role,
            "competency": snap.competency,
            "score": snap.score,
            "session_id": snap.session_id,
            "created_at": snap.created_at.isoformat() if snap.created_at else None,
        }
        for snap in snapshots_db
    ]

    return {
        "version": "1.0",
        "user": user_data,
        "profiles": profiles,
        "sessions": sessions,
        "competency_snapshots": competencies,
    }
