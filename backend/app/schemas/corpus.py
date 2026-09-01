from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from app.models.enums import ChunkRole, ChunkSourceType, ChunkType


class CorpusChunkSchema(BaseModel):
    id: str
    title: str = ""
    type: ChunkType
    role: ChunkRole = ChunkRole.BOTH
    competency_tags: list[str] = Field(default_factory=list)
    difficulty: str = "fresher"
    text: str
    source_type: ChunkSourceType
    source_note: str
    active: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def validate_id(cls, v: str) -> str:
        if not v or not re.match(r"^[a-zA-Z0-9_-]+$", v):
            raise ValueError(
                f"Invalid chunk ID '{v}': must be non-empty alphanumeric with hyphens/underscores"
            )
        return v

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        if not v or len(v.strip()) < 10:
            raise ValueError("Corpus chunk text must be at least 10 characters")
        return v.strip()

    @field_validator("source_note")
    @classmethod
    def validate_source_note(cls, v: str) -> str:
        if not v or len(v.strip()) < 3:
            raise ValueError("Corpus chunk source_note must be non-empty")
        return v.strip()

    @model_validator(mode="after")
    def validate_chunk(self) -> CorpusChunkSchema:
        if not self.competency_tags:
            raise ValueError("Corpus chunk must contain at least one competency tag")
        if not self.title:
            self.title = self.id.replace("_", " ").title()
        return self


class CorpusQueryRequest(BaseModel):
    query_text: str
    role: ChunkRole | None = None
    target_competency: str | None = None
    chunk_types: list[ChunkType] | None = None
    k: int = 5


class CorpusQueryResult(BaseModel):
    chunk: CorpusChunkSchema
    similarity_score: float
