.PHONY: install migrate seed dev test lint format check eval-consistency eval-interviewer

install:
	cd backend && python -m venv .venv && .venv/bin/pip install -e ".[dev]"
	cd frontend && npm install

migrate:
	cd backend && .venv/bin/alembic upgrade head

seed:
	cd backend && .venv/bin/python -c "from app.db import SessionLocal; from app.services.question_service import load_seed_bank; from app.services.rubric_registry import registry; from pathlib import Path; db=SessionLocal(); print('seeded', load_seed_bank(db)); registry.load_all(Path('app/content/rubrics').resolve()); db.close()"

dev:
	cd backend && .venv/bin/uvicorn app.main:app --reload --port 8020

test:
	cd backend && .venv/bin/python -m pytest
	cd frontend && npm run build

lint:
	cd backend && .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy app/ai app/services

format:
	cd backend && .venv/bin/ruff check . --fix && .venv/bin/ruff format .

check: lint test

# Phase 10 / Phase 17. Evaluator consistency harness.
eval-consistency:
	cd backend && .venv/bin/python scripts/eval_consistency.py

# Phase 18. Interviewer quality evaluation harness.
eval-interviewer:
	cd backend && .venv/bin/python scripts/eval_interviewer.py

# One-time: rebuild corpus embeddings after switching to OpenAI (requires OPENAI_API_KEY).
reembed-corpus:
	cd backend && .venv/bin/python scripts/rebuild_corpus_embeddings.py
