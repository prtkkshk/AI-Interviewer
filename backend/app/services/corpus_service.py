from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.provider import LLMProvider
from app.config import get_settings
from app.models.corpus import CorpusChunk, CorpusEmbedding
from app.models.enums import ChunkRole, ChunkType
from app.schemas.corpus import CorpusChunkSchema

logger = logging.getLogger("aic.corpus")

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parent.parent / "content" / "corpus"


def load_chunks_from_yaml(dir_path: Path | None = None) -> list[CorpusChunkSchema]:
    """Scan and validate all YAML corpus chunk files from the given directory."""
    target_dir = dir_path or DEFAULT_CORPUS_DIR
    if not target_dir.exists():
        logger.warning(f"Corpus directory does not exist: {target_dir}")
        return []

    chunks: list[CorpusChunkSchema] = []
    seen_ids: set[str] = set()

    for yaml_path in target_dir.rglob("*.yaml"):
        # Ignore draft subdirectories if specified
        if "drafts" in yaml_path.parts:
            continue
        try:
            with open(yaml_path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if not data:
                    continue
                items = data if isinstance(data, list) else [data]
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    chunk_schema = CorpusChunkSchema.model_validate(item)
                    if chunk_schema.id in seen_ids:
                        raise ValueError(
                            f"Duplicate corpus chunk ID '{chunk_schema.id}' in {yaml_path}"
                        )
                    seen_ids.add(chunk_schema.id)
                    chunks.append(chunk_schema)
        except Exception as exc:
            logger.error(f"Error parsing corpus YAML file {yaml_path}: {exc}")
            raise

    for yml_path in target_dir.rglob("*.yml"):
        if "drafts" in yml_path.parts:
            continue
        try:
            with open(yml_path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if not data:
                    continue
                items = data if isinstance(data, list) else [data]
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    chunk_schema = CorpusChunkSchema.model_validate(item)
                    if chunk_schema.id in seen_ids:
                        raise ValueError(
                            f"Duplicate corpus chunk ID '{chunk_schema.id}' in {yml_path}"
                        )
                    seen_ids.add(chunk_schema.id)
                    chunks.append(chunk_schema)
        except Exception as exc:
            logger.error(f"Error parsing corpus YML file {yml_path}: {exc}")
            raise

    logger.info(f"Loaded and validated {len(chunks)} corpus chunks from {target_dir}")
    return chunks


def sync_corpus_to_db(
    db: Session,
    chunks: list[CorpusChunkSchema] | None = None,
    dir_path: Path | None = None,
) -> dict[str, int]:
    """Sync YAML corpus chunks into the database."""
    if chunks is None:
        chunks = load_chunks_from_yaml(dir_path)

    inserted = 0
    updated = 0
    active_count = 0

    for schema in chunks:
        existing = db.execute(
            select(CorpusChunk).where(CorpusChunk.id == schema.id)
        ).scalar_one_or_none()

        if existing:
            existing.title = schema.title
            existing.type = schema.type
            existing.role = schema.role
            existing.competency_tags = schema.competency_tags
            existing.difficulty = schema.difficulty
            existing.text = schema.text
            existing.source_type = schema.source_type
            existing.source_note = schema.source_note
            existing.active = schema.active
            existing.metadata_json = schema.metadata
            updated += 1
        else:
            new_chunk = CorpusChunk(
                id=schema.id,
                title=schema.title,
                type=schema.type,
                role=schema.role,
                competency_tags=schema.competency_tags,
                difficulty=schema.difficulty,
                text=schema.text,
                source_type=schema.source_type,
                source_note=schema.source_note,
                active=schema.active,
                metadata_json=schema.metadata,
            )
            db.add(new_chunk)
            inserted += 1

        if schema.active:
            active_count += 1

    db.commit()
    logger.info(
        f"Corpus sync completed: {inserted} inserted, {updated} updated, {active_count} active."
    )
    return {
        "loaded": len(chunks),
        "inserted": inserted,
        "updated": updated,
        "active": active_count,
    }


async def build_or_update_embeddings(
    db: Session,
    provider: LLMProvider,
    *,
    force: bool = False,
    active_only: bool = True,
    model: str | None = None,
    batch_size: int = 32,
) -> int:
    """Generate and persist vector embeddings for corpus chunks lacking embeddings."""
    stmt = select(CorpusChunk)
    if active_only:
        stmt = stmt.where(CorpusChunk.active.is_(True))
    chunks = db.execute(stmt).scalars().all()

    target_chunks: list[CorpusChunk] = []
    for c in chunks:
        if force or c.embedding is None:
            target_chunks.append(c)

    if not target_chunks:
        logger.info("All selected corpus chunks already have up-to-date embeddings.")
        return 0

    resolved_model: str = str(
        model
        or getattr(getattr(provider, "profile", None), "embedding_model", None)
        or (get_settings().profile.embedding_model if get_settings() else None)
        or getattr(provider, "explicit_model", None)
        or "mock-embedding"
    )
    embedded_count = 0

    for i in range(0, len(target_chunks), batch_size):
        batch = target_chunks[i : i + batch_size]
        texts_to_embed = [
            f"[{(chunk.type.value if hasattr(chunk.type, 'value') else str(chunk.type))}] {chunk.title}: {chunk.text}"
            for chunk in batch
        ]
        vectors = await provider.embed(texts_to_embed, model=model)

        for chunk, vec in zip(batch, vectors, strict=False):
            vec_arr = np.array(vec, dtype=np.float32)
            # Ensure normalized
            norm = np.linalg.norm(vec_arr)
            if norm > 0:
                vec_arr = vec_arr / norm
            vec_bytes = vec_arr.tobytes()
            existing_emb: CorpusEmbedding | None = chunk.embedding

            if existing_emb is not None:
                existing_emb.model_id = resolved_model
                existing_emb.dim = len(vec_arr)
                existing_emb.vector_bytes = vec_bytes
            else:
                emb = CorpusEmbedding(
                    chunk_id=chunk.id,
                    model_id=resolved_model,
                    dim=len(vec_arr),
                    vector_bytes=vec_bytes,
                )
                db.add(emb)
            embedded_count += 1

        db.commit()

    logger.info(
        f"Built embeddings for {embedded_count} corpus chunks using model {resolved_model}."
    )
    return embedded_count


def get_active_chunks(
    db: Session,
    *,
    role: ChunkRole | None = None,
    chunk_types: list[ChunkType] | None = None,
    competency: str | None = None,
) -> list[CorpusChunk]:
    """Retrieve active corpus chunks with optional role, type, and competency filters."""
    query = select(CorpusChunk).where(CorpusChunk.active.is_(True))

    if role and role != ChunkRole.BOTH:
        query = query.where((CorpusChunk.role == role) | (CorpusChunk.role == ChunkRole.BOTH))

    if chunk_types:
        query = query.where(CorpusChunk.type.in_(chunk_types))

    chunks = db.execute(query).scalars().all()

    if competency:
        comp_lower = competency.lower()
        chunks = [c for c in chunks if any(comp_lower in tag.lower() for tag in c.competency_tags)]

    return list(chunks)
