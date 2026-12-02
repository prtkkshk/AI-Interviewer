"""One-time database setup: tables, seed content, interview corpus + embeddings.

Run once after creating the database (POST/GET /api/admin/setup, or
``python scripts/setup_db.py``). Idempotent: safe to run again; embeddings are only
built for chunks that don't have one yet.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.db import Base, SessionLocal, engine

logger = logging.getLogger("aic.setup")


def create_schema() -> str:
    """Create tables from the models, then mark Alembic as up to date (stamp head).

    The historical Alembic migrations were written for SQLite and fail on Postgres
    (enum types), so a fresh Postgres database is built from the models directly.
    """
    from sqlalchemy import inspect

    if "interview_sessions" in inspect(engine).get_table_names():
        return "schema already present"
    import app.models  # noqa: F401 - register all models on the metadata

    Base.metadata.create_all(bind=engine)
    try:
        from alembic import command
        from alembic.config import Config

        root = Path(__file__).resolve().parent.parent.parent
        cfg = Config(str(root / "alembic.ini"))
        cfg.set_main_option("script_location", str(root / "alembic"))
        command.stamp(cfg, "head")
        return "tables created + alembic stamped head"
    except Exception:  # noqa: BLE001
        logger.exception("alembic stamp failed (tables were still created)")
        return "tables created (alembic stamp failed)"


async def run_setup() -> dict[str, Any]:
    from sqlalchemy import update

    from app.ai.openai_provider import OpenAIProvider
    from app.models.corpus import CorpusChunk
    from app.services.corpus_service import build_or_update_embeddings, sync_corpus_to_db
    from app.services.question_service import load_seed_bank
    from app.services.scenario_service import load_scenarios

    out: dict[str, Any] = {"schema": create_schema()}
    settings = get_settings()
    db = SessionLocal()
    try:
        out["questions_inserted"] = load_seed_bank(db)
        out["scenarios"] = load_scenarios(db)
        out["corpus"] = sync_corpus_to_db(db)
        db.execute(update(CorpusChunk).values(active=True))
        db.commit()
        if settings.profile.provider_type == "openai" and settings.resolved_openai_api_key:
            out["embedded_new"] = await build_or_update_embeddings(
                db, OpenAIProvider(), active_only=True
            )
        else:
            out["embedded_new"] = "skipped (no OpenAI key/profile)"
    finally:
        db.close()
    return out


def corpus_ready() -> bool:
    """Cheap startup check (no writes, no embedding)."""
    from sqlalchemy import func, select

    from app.models.corpus import CorpusChunk

    db = SessionLocal()
    try:
        return (db.execute(select(func.count()).select_from(CorpusChunk)).scalar_one() or 0) > 0
    except Exception:  # noqa: BLE001
        return False
    finally:
        db.close()
