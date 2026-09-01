from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import QuestionBank

router = APIRouter(prefix="/api/questions", tags=["questions"])


class QuestionResponse(BaseModel):
    id: str
    role: str
    mode: str
    competency: str
    text: str
    source_type: str
    parent_question_id: str | None
    difficulty: str
    active: bool

    class Config:
        from_attributes = True


@router.get("", response_model=list[QuestionResponse])
def get_questions(
    role: str | None = Query(None, description="Filter by role"),
    mode: str | None = Query(None, description="Filter by mode"),
    db: Session = Depends(get_db),
):
    query = select(QuestionBank)
    if role:
        query = query.where(QuestionBank.role == role)
    if mode:
        query = query.where(QuestionBank.mode == mode)

    return list(db.scalars(query).all())
