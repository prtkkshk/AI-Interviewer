"""Feedback service — manages post-session beta tester feedback submissions.

Framework-free and explicitly scoped by user_id.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.errors import NotFound
from app.models.feedback import FeedbackSubmission
from app.models.session import InterviewSession
from app.schemas.feedback import FeedbackCreate

logger = logging.getLogger("aic.feedback")


def create_feedback(
    db: Session,
    *,
    user_id: str,
    session_id: str,
    data: FeedbackCreate,
) -> FeedbackSubmission:
    """Record a feedback submission for a completed session."""
    session = (
        db.query(InterviewSession)
        .filter(InterviewSession.id == session_id, InterviewSession.user_id == user_id)
        .first()
    )
    if not session:
        raise NotFound("Session not found")

    submission = FeedbackSubmission(
        user_id=user_id,
        session_id=session_id,
        rating=data.rating,
        harder_than_chatgpt=data.harder_than_chatgpt,
        free_text=data.free_text,
    )
    db.add(submission)
    db.commit()
    db.refresh(submission)
    logger.info(
        "feedback_submitted session_id=%s user_id=%s rating=%d harder_than_chatgpt=%s",
        session_id,
        user_id,
        submission.rating,
        submission.harder_than_chatgpt,
    )
    return submission


def get_feedback_for_session(
    db: Session,
    *,
    user_id: str,
    session_id: str,
) -> FeedbackSubmission | None:
    """Retrieve feedback submission for a given session."""
    return (
        db.query(FeedbackSubmission)
        .filter(FeedbackSubmission.session_id == session_id, FeedbackSubmission.user_id == user_id)
        .first()
    )
