"""Seed initial questions, scenarios, and rubrics into the database."""

from __future__ import annotations

from pathlib import Path

from app.db import SessionLocal
from app.services.corpus_service import sync_corpus_to_db
from app.services.question_service import load_seed_bank
from app.services.rubric_registry import registry
from app.services.scenario_service import load_scenarios


def main() -> None:
    db = SessionLocal()
    try:
        q = load_seed_bank(db)
        s = load_scenarios(db)
        rubric_dir = (
            Path(__file__).resolve().parent.parent / "app" / "content" / "rubrics"
        ).resolve()
        registry.load_all(rubric_dir)
        c = sync_corpus_to_db(db)
        print(
            f"Seeded: {q} questions, {s} scenarios, {len(registry.dimensions)} rubric dimensions, {c['loaded']} corpus chunks."
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
