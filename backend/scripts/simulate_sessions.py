import asyncio
import uuid

from app.ai.mock import MockProvider
from app.db import SessionLocal
from app.models.enums import Mode, Role
from app.services.session_service import create_session, submit_answer


async def run_sessions():
    db = SessionLocal()
    provider = MockProvider()

    # Needs a mock user and profile
    user_id = "test_user_" + str(uuid.uuid4())
    from app.models import User

    db.add(User(id=user_id, email="test@test.com", password_hash="test"))
    db.commit()

    modes = [Mode.STANDARD, Mode.PRODUCT_SENSE, Mode.METRICS, Mode.BEHAVIORAL]
    roles = [Role.PM, Role.AI_PM]

    results = []

    from app.services.question_service import load_seed_bank

    load_seed_bank(db)

    for role in roles:
        for mode in modes:
            print(f"Running {role} - {mode}...")
            try:
                session = await create_session(
                    db, provider, user_id=user_id, role=role, mode=mode, target_turns=5
                )

                for _ in range(5):
                    # Answer the question
                    turn = session.turns[-1]
                    res = await submit_answer(
                        db,
                        provider,
                        session_id=session.id,
                        user_id=user_id,
                        answer_text="Here is my answer to " + turn.question_text,
                    )
                    if res.finished:
                        break

                # Check eval
                from app.models.evaluation import EvaluationJob
                from app.services.evaluation_service import run_evaluation_pipeline

                job = EvaluationJob(session_id=session.id, user_id=user_id, status="pending")
                db.add(job)
                db.commit()
                await run_evaluation_pipeline(session.id, user_id, db, provider)

                results.append(f"{role} - {mode}: SUCCESS")
            except Exception as e:
                results.append(f"{role} - {mode}: ERROR - {str(e)}")
                import traceback

                traceback.print_exc()

    print("\nResults:")
    for r in results:
        print(r)


if __name__ == "__main__":
    asyncio.run(run_sessions())
