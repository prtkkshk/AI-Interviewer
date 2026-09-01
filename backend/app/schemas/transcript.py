"""The observable view of a session.

This is the ONLY thing the evaluator (Phase 3) is allowed to see. It is built by explicitly
listing the fields to include -- never by copying a dict and deleting keys -- so that a new
hidden field added later cannot leak by default (design.md s5.1).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from app.models import InterviewSession


class TranscriptTurn(BaseModel):
    turn_id: str
    index: int
    turn_type: str
    question: str
    answer: str | None


class PublicTranscript(BaseModel):
    session_id: str
    role: str
    mode: str
    target_turns: int
    turns: list[TranscriptTurn]
    candidate_profile: dict[str, Any] | None = None

    @classmethod
    def from_session(cls, session: InterviewSession) -> PublicTranscript:
        return cls(
            session_id=session.id,
            role=session.role,
            mode=session.mode,
            target_turns=session.target_turns,
            candidate_profile=session.profile_snapshot,
            turns=[
                TranscriptTurn(
                    turn_id=turn.id,
                    index=turn.index,
                    turn_type=turn.turn_type,
                    question=turn.question_text,
                    answer=turn.answer_text,
                )
                for turn in sorted(session.turns, key=lambda t: t.index)
            ],
        )

    def answered_count(self) -> int:
        return sum(1 for turn in self.turns if turn.answer)
