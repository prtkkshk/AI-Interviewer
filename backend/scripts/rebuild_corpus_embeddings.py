"""One-time script to rebuild corpus embeddings after switching to OpenAI.

Usage (from backend/):
    .venv/Scripts/python scripts/rebuild_corpus_embeddings.py

Requires:
    - AIC_MODEL_PROFILE set to an OpenAI profile (e.g. "openai-fast")
    - A valid OPENAI_API_KEY in .env or environment
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.db import SessionLocal  # noqa: E402


async def main() -> None:
    settings = get_settings()
    provider_type = settings.profile.provider_type

    if provider_type != "openai":
        raise SystemExit(
            f"AIC_MODEL_PROFILE is {settings.model_profile!r} (provider_type={provider_type!r}). "
            "This script requires an OpenAI profile (e.g. openai-fast). "
            "Set AIC_MODEL_PROFILE=openai-fast in your .env and retry."
        )

    api_key = settings.resolved_openai_api_key
    if not api_key:
        raise SystemExit(
            "No OPENAI_API_KEY configured. Set it in .env or as an environment variable."
        )

    from sqlalchemy import update  # noqa: E402

    from app.ai.openai_provider import OpenAIProvider  # noqa: E402
    from app.models.corpus import CorpusChunk  # noqa: E402
    from app.services.corpus_service import (  # noqa: E402
        build_or_update_embeddings,
        sync_corpus_to_db,
    )

    provider = OpenAIProvider()
    db = SessionLocal()
    try:
        sync_res = sync_corpus_to_db(db)
        print(
            f"Synced {sync_res['loaded']} corpus chunks from YAML "
            f"({sync_res['inserted']} inserted, {sync_res['updated']} updated)."
        )
        db.execute(update(CorpusChunk).values(active=True))
        db.commit()

        count = await build_or_update_embeddings(db, provider, force=True, active_only=False)
        print(
            f"Successfully embedded {count} corpus chunks using OpenAI model "
            f"{settings.profile.embedding_model}."
        )
    finally:
        db.close()


if __name__ == "__main__":
    asyncio.run(main())
