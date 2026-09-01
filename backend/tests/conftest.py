from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

os.environ["AIC_MODEL_PROFILE"] = "mock"
os.environ.setdefault("AIC_DATABASE_URL", "sqlite://")

# Force V2 flags to safe test defaults to prevent developer .env leakage.
# Tests that need V2 flags enabled use monkeypatch.setenv() per-test.
for _v2key in (
    "AIC_V2_ENGINE_ENABLED",
    "AIC_V2_TURN_ANALYZER_ENABLED",
    "AIC_V2_PLANNER_ENABLED",
    "AIC_V2_DIFFICULTY_ENABLED",
    "AIC_V2_TERMINATION_ENABLED",
    "AIC_V2_STREAMING_ENABLED",
    "AIC_V2_VOICE_ENABLED",
    "AIC_V2_LANGGRAPH_ENABLED",
):
    os.environ[_v2key] = "false"

from app.ai.mock import MockProvider  # noqa: E402
from app.config import get_settings as _get_settings  # noqa: E402
from app.db import Base, _make_engine, get_db  # noqa: E402
from app.deps import current_user_id, get_provider  # noqa: E402
from app.main import app  # noqa: E402
from app.models import User  # noqa: E402
from app.services.question_service import load_seed_bank  # noqa: E402

TEST_USER_ID = "test-user-000000000000000000000"
OTHER_USER_ID = "other-user-00000000000000000000"


@pytest.fixture
def db() -> Iterator[Session]:
    engine = _make_engine(
        "sqlite://", poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, future=True)
    session = factory()
    session.add(User(id=TEST_USER_ID, email="test@localhost", display_name="Test"))
    session.add(User(id=OTHER_USER_ID, email="other@localhost", display_name="Other"))
    session.commit()
    load_seed_bank(session)
    from app.services.scenario_service import load_scenarios

    load_scenarios(session)
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)


@pytest.fixture
def provider() -> MockProvider:
    def router(messages: list) -> str:
        text = messages[-1].content
        if "role_target" in text:
            import json

            return json.dumps(
                {
                    "role_target": "Mock Role",
                    "resume_evidence": [],
                    "jd_emphasis": [],
                    "skills": ["Mocking"],
                    "notes": "",
                }
            )
        return "What metric would tell you that worked?"

    return MockProvider(router=router)


@pytest.fixture
def client(db: Session, provider: MockProvider) -> Iterator[TestClient]:
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_provider] = lambda: provider
    app.dependency_overrides[current_user_id] = lambda: TEST_USER_ID
    _get_settings.cache_clear()
    # Skip the lifespan: the fixture DB is already migrated and seeded.
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    _get_settings.cache_clear()
