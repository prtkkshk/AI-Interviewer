from __future__ import annotations

from enum import StrEnum


class Role(StrEnum):
    PM = "pm"
    AI_PM = "ai_pm"


class Mode(StrEnum):
    STANDARD = "standard"
    PRODUCT_SENSE = "product_sense"
    METRICS = "metrics"
    BEHAVIORAL = "behavioral"


class SessionStatus(StrEnum):
    CREATED = "created"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    # PAUSED: candidate-initiated, resumable. Distinct from ABANDONED, which is a
    # genuinely dead session that must not be resumed (runtime-audit BUG-H1).
    PAUSED = "paused"
    ABANDONED = "abandoned"
    EVALUATING = "evaluating"
    EVALUATED = "evaluated"


class TurnType(StrEnum):
    MAIN = "main"
    FOLLOW_UP = "follow_up"
    PUSHBACK = "pushback"
    CLUE_REVEAL = "clue_reveal"
    SYSTEM = "system"


class SourceType(StrEnum):
    CURATED = "curated"
    AI_VARIANT = "ai_variant"


class ChunkType(StrEnum):
    QUESTION_PATTERN = "question_pattern"
    FRAMEWORK = "framework"
    INTERVIEWER_MOVE = "interviewer_move"
    CASE_ARCHETYPE = "case_archetype"
    ANSWER_EXEMPLAR = "answer_exemplar"


class ChunkRole(StrEnum):
    PM = "pm"
    AI_PM = "ai_pm"
    BOTH = "both"


class ChunkSourceType(StrEnum):
    AUTHORED = "authored"
    REAL_CONTENT_PATTERN = "real_content_pattern"
    LICENSED_PARAPHRASE = "licensed_paraphrase"
    SYNTHESIZED = "synthesized"
