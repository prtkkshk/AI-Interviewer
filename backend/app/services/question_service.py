"""Seed-bank loading and question selection.

PRD s7.3: questions come from a curated bank; the model only produces variations of seeds
(Phase 2). Selection here spreads across competencies so a 6-question session does not ask
four framing questions in a row.
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.models import InterviewSession, QuestionBank, SessionTurn
from app.models.enums import SourceType

CONTENT_DIR = Path(__file__).resolve().parent.parent / "content" / "questions"


def load_seed_bank(db: Session, content_dir: Path | None = None) -> int:
    """Idempotent: seeds are keyed by their stable YAML id, so re-running is safe."""
    directory = content_dir or CONTENT_DIR
    inserted = 0
    for path in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        role, mode = data["role"], data["mode"]
        for item in data["questions"]:
            existing = db.get(QuestionBank, item["id"])
            if existing is not None:
                existing.text = item["text"].strip()
                existing.competency = item["competency"]
                existing.role = role
                existing.mode = mode
                continue
            db.add(
                QuestionBank(
                    id=item["id"],
                    role=role,
                    mode=mode,
                    competency=item["competency"],
                    text=item["text"].strip(),
                    source_type=SourceType.CURATED,
                )
            )
            inserted += 1
    db.commit()
    return inserted


def select_next_question(
    db: Session,
    *,
    session_id: str,
    user_id: str,
    role: str,
    mode: str,
    competency: str | None = None,
    no_repeat_sessions: int = 3,
    rng: random.Random | None = None,
) -> QuestionBank:
    """Pick an unused seed, preferring competencies not yet covered in this session."""
    picker = rng or random.Random()

    used_in_current_session = set(
        db.scalars(
            select(SessionTurn.question_id).where(
                SessionTurn.session_id == session_id, SessionTurn.question_id.is_not(None)
            )
        ).all()
    )

    # Get recent sessions for user
    recent_session_ids = db.scalars(
        select(InterviewSession.id)
        .where(InterviewSession.user_id == user_id)
        .order_by(desc(InterviewSession.created_at))
        .limit(no_repeat_sessions)
    ).all()

    recently_used_ids = set()
    if recent_session_ids:
        recently_used_ids = set(
            db.scalars(
                select(SessionTurn.question_id).where(
                    SessionTurn.session_id.in_(recent_session_ids),
                    SessionTurn.question_id.is_not(None),
                )
            ).all()
        )

    query = select(QuestionBank).where(
        QuestionBank.role == role,
        QuestionBank.mode == mode,
        QuestionBank.active.is_(True),
    )
    if competency:
        query = query.where(QuestionBank.competency == competency)

    candidates = list(db.scalars(query).all())

    if not candidates:
        raise LookupError(
            f"No questions in the bank for role={role!r} mode={mode!r} competency={competency!r}"
        )

    # Exclude questions used in current session
    unused = [q for q in candidates if q.id not in used_in_current_session]

    # Exclude recently used questions if we still have enough candidates
    unused_and_not_recent = [q for q in unused if q.id not in recently_used_ids]
    if unused_and_not_recent:
        unused = unused_and_not_recent
    elif not unused:
        # Fallback if we somehow used everything (e.g. asking more questions than bank size)
        unused = candidates

    covered_competencies = {q.competency for q in candidates if q.id in used_in_current_session}
    fresh_competency = [q for q in unused if q.competency not in covered_competencies]

    return picker.choice(fresh_competency or unused)
