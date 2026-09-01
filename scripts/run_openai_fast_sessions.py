"""Phase 13 live session runner on openai-fast profile.

Runs real sessions end-to-end through the full live interviewer, classifier, and evaluator
pipeline against OpenAI API, measuring turn latencies, token counts, and cost/session.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

# Add backend directory to sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

import dotenv
dotenv.load_dotenv(BACKEND_DIR.parent / ".env")

os.environ["AIC_MODEL_PROFILE"] = "openai-fast"

from sqlalchemy.orm import sessionmaker

from app.ai.openai_provider import OpenAIProvider
from app.ai.pricing_table import calculate_cost_usd
from app.config import get_settings
from app.db import SessionLocal
from app.models.enums import Mode, Role
from app.models.evaluation import EvaluationJob, EvaluationResult
from app.models.session import InterviewSession
from app.models.user import User
from app.services import evaluation_service, question_service, scenario_service, session_service

SAMPLE_ANSWERS_PM_STANDARD = [
    (
        "To improve retention for a ride-sharing app, I would start by segmenting users who churn after their "
        "first 3 rides versus power riders. For first-time riders, the primary friction is often driver arrival "
        "delays or unexpected surge pricing. I would test a guaranteed pickup window with micro-incentives. "
        "The primary metric to track would be Day-30 retention of new cohorts."
    ),
    (
        "I would evaluate the tradeoff between short-term revenue from surge pricing and long-term customer lifetime "
        "value. If surge causes a 15% drop in subsequent bookings within 7 days, we should cap surge multipliers "
        "for first-time riders and subsidize driver supply during localized demand spikes."
    ),
    (
        "My prioritization framework uses RICE: Reach (all new riders in top 5 metro markets), Impact (3/5 on D30 retention), "
        "Confidence (80% based on user interview data), and Effort (2 sprints for backend dispatch adjustments)."
    ),
    (
        "To validate this before a full rollout, I would run an A/B test on a 10% slice of new riders in Chicago and Austin. "
        "We'll monitor conversion to ride 4, average ETA, driver acceptance rate, and net unit economics per trip."
    ),
    (
        "If the test shows a 5% lift in retention but a 2% dip in driver margins, I would recommend proceeding only if the "
        "increased customer lifetime value covers the driver subsidy within a 90-day payback horizon."
    ),
    (
        "In summary, the structured approach targets the specific churn trigger for new riders while strictly bounding unit economics."
    ),
]

SAMPLE_ANSWERS_PM_PRODUCT_SENSE = [
    (
        "I would design a grocery delivery app for elderly users. The primary user pain points are vision impairment, "
        "dexterity limitations, and anxiety around digital payments. The core experience must prioritize voice-first ordering, "
        "high-contrast large typography, and repeat-order simplicity."
    ),
    (
        "I hear the pushback about voice recognition accuracy with varied accents. To mitigate this, every voice order "
        "presents a visual confirmation card with high-contrast text and asks for a simple single-tap confirmation or verbal 'yes'. "
        "We also provide an optional family-assisted checkout flow where a caregiver can review the cart."
    ),
    (
        "Regarding unit economics and smaller basket sizes for seniors: we can partner with local pharmacies and Medicare advantage "
        "plans to bundle essential recurring prescriptions with weekly fresh grocery staples, driving basket size from $25 to $65."
    ),
    (
        "For the minimum viable product, I would focus exclusively on 100 essential household and dietary items, with scheduled "
        "weekly delivery slots rather than on-demand 30-minute delivery to minimize logistics costs."
    ),
    (
        "Success for the pilot will be measured by weekly repeat order rate (target >= 60%), order accuracy (>= 98%), and Net Promoter Score "
        "among seniors aged 65+."
    ),
]

SAMPLE_ANSWERS_PM_METRICS = [
    (
        "A 12% drop in marketplace conversion is severe. I would first clarify if this is localized to iOS vs Android, a specific "
        "geographic region, or a particular product category. Can you tell me if the drop occurred uniformly across all platforms?"
    ),
    (
        "Since the drop is concentrated on mobile web checkout, I want to check if a recent deployment touched the payment gateway "
        "or if third-party authentication had increased error rates. Did checkout funnel step-2 latency increase?"
    ),
    (
        "The increased latency on payment verification suggests an API timeout with our secondary payment processor. I would check the "
        "error code distribution on failed transactions during that timeframe."
    ),
    (
        "With 80% of failures showing timeout on 3D-Secure authentication, the root cause is a degraded integration endpoint from our banking partner. "
        "I recommend immediately failing over 100% of checkout traffic to the primary gateway and notifying the vendor."
    ),
    (
        "To prevent future occurrences, we need automated circuit breakers on payment gateway latency and synthetic monitoring on 3D-secure handshakes."
    ),
]

SAMPLE_ANSWERS_AIPM = [
    (
        "When designing an AI-powered customer support copilot for enterprise agents, I focus on two core metrics: First Contact Resolution (FCR) "
        "and Agent Handling Time (AHT). The AI should draft responses while retrieving ground-truth documentation from the knowledge base with citations."
    ),
    (
        "To address hallucinations, we implement strict RAG constraints with an attribution threshold of 0.85 cosine similarity against approved SOPs. "
        "If confidence is below threshold, the copilot refuses to draft and provides raw search links instead."
    ),
    (
        "For latency, we use a tiered architecture: a fast 3B parameter model handles intent categorization in 150ms, while a larger reasoning model "
        "synthesizes complex troubleshooting steps asynchronously."
    ),
    (
        "We measure model drift by sampling 500 conversations weekly for human expert evaluation on groundedness, tone, and policy adherence."
    ),
    (
        "In production rollout, we start with a shadow deployment where the model generates suggestions logged for QA without displaying them to agents, "
        "advancing to a 20% live pilot once offline precision reaches 92%."
    ),
]


async def run_single_session(
    session_num: int,
    role: str,
    mode: str,
    answers: list[str],
    provider: OpenAIProvider,
    db_factory: sessionmaker,
) -> dict:
    print(f"\n=======================================================")
    print(f"Starting Session {session_num}: Role={role}, Mode={mode}")
    print(f"=======================================================")

    with db_factory() as db:
        user = db.query(User).filter_by(id="openai-test-user-v2").first()
        if not user:
            user = User(id="openai-test-user-v2", email="openai_v2@aic.local")
            db.add(user)
            db.commit()

        # Seed question bank / scenario bank if empty
        question_service.load_seed_bank(db)
        if mode == Mode.METRICS:
            scenario_service.load_scenarios(db)

        # 1. Create Session
        t0 = time.perf_counter()
        session = await session_service.create_session(
            db,
            provider,
            user_id=user.id,
            role=role,
            mode=mode,
            target_turns=len(answers),
        )
        session_id = session.id
        create_latency_ms = int((time.perf_counter() - t0) * 1000)
        print(f"Session created: id={session_id}, initial question ready in {create_latency_ms}ms")

        turn_latencies = []

        # 2. Answer turns loop
        for turn_idx, answer in enumerate(answers):
            current_turn = next((t for t in session.turns if t.answer_text is None), None)
            if not current_turn:
                print(f"Turn {turn_idx}: No open turn found, session finished early.")
                break

            print(f"\n--- Turn {turn_idx + 1}/{len(answers)} ({current_turn.turn_type}) ---")
            print(f"Interviewer: {current_turn.question_text[:120]}...")
            print(f"Candidate: {answer[:90]}...")

            t_turn = time.perf_counter()
            result = await session_service.submit_answer(
                db,
                provider,
                session_id=session_id,
                user_id=user.id,
                answer_text=answer,
            )
            turn_ms = int((time.perf_counter() - t_turn) * 1000)
            turn_latencies.append(turn_ms)
            print(f"Turn {turn_idx + 1} processed in {turn_ms}ms (finished={result.finished})")

            session = result.session
            if result.finished:
                break

        # 3. Complete and Evaluate
        print(f"\nStarting Evaluation for session {session_id}...")
        t_eval_start = time.perf_counter()
        eval_job = EvaluationJob(session_id=session_id, user_id=user.id, status="running")
        db.add(eval_job)
        db.commit()

        await evaluation_service.run_evaluation_pipeline(
            session_id=session_id,
            user_id=user.id,
            db=db,
            provider=provider,
        )
        eval_latency_ms = int((time.perf_counter() - t_eval_start) * 1000)
        print(f"Evaluation completed in {eval_latency_ms}ms")

        # 4. Fetch final session state and cost
        db.refresh(session)
        total_cost = session.total_cost_usd or 0.0

        eval_results = db.query(EvaluationResult).filter_by(session_id=session_id).all()
        scores = [f"{r.dimension}: {r.score or 'Abstained'}" for r in eval_results]

        avg_turn_latency = sum(turn_latencies) / max(len(turn_latencies), 1)

        print(f"\n>>> Session {session_num} Summary <<<")
        print(f"Total Session Cost: ${total_cost:.6f}")
        print(f"Avg Turn Latency: {avg_turn_latency:.1f}ms")
        print(f"Eval Latency: {eval_latency_ms}ms")
        print(f"Evaluation Scores ({len(eval_results)} dimensions): {', '.join(scores[:4])}...")

        return {
            "session_num": session_num,
            "session_id": session_id,
            "role": role,
            "mode": mode,
            "turns_count": len(turn_latencies),
            "avg_turn_latency_ms": int(avg_turn_latency),
            "eval_latency_ms": eval_latency_ms,
            "total_cost_usd": total_cost,
            "dimensions_scored": len(eval_results),
        }


async def main():
    settings = get_settings()
    print("===================================================================")
    print("AI Interview Coach v2 · Phase 13 OpenAI-Fast Empirical Measurement")
    print(f"Active Profile: {settings.model_profile}")
    print(f"Interviewer Model: {settings.profile.interviewer_model}")
    print(f"Classifier Model: {settings.profile.classifier_model}")
    print(f"Evaluator Model: {settings.profile.evaluator_model}")
    print("===================================================================")

    from app.db import Base, SessionLocal, engine
    Base.metadata.create_all(bind=engine)
    db_factory = SessionLocal
    provider = OpenAIProvider()

    sessions_config = [
        (1, Role.PM, Mode.STANDARD, SAMPLE_ANSWERS_PM_STANDARD),
        (2, Role.PM, Mode.PRODUCT_SENSE, SAMPLE_ANSWERS_PM_PRODUCT_SENSE),
        (3, Role.PM, Mode.METRICS, SAMPLE_ANSWERS_PM_METRICS),
    ]

    results = []
    for s_num, role, mode, answers in sessions_config:
        res = await run_single_session(s_num, role, mode, answers, provider, db_factory)
        results.append(res)

    print("\n\n=========================================================================================")
    print("PHASE 13 EMPIRICAL COST & LATENCY MEASUREMENT REPORT")
    print("=========================================================================================")
    print(f"{'Session':<10} | {'Role':<10} | {'Mode':<14} | {'Turns':<6} | {'Avg Turn (ms)':<14} | {'Eval (ms)':<10} | {'Cost (USD)':<10}")
    print("-" * 89)
    total_cost_all = 0.0
    for r in results:
        total_cost_all += r["total_cost_usd"]
        print(
            f"#{r['session_num']:<9} | {r['role']:<10} | {r['mode']:<14} | {r['turns_count']:<6} | "
            f"{r['avg_turn_latency_ms']:<14} | {r['eval_latency_ms']:<10} | ${r['total_cost_usd']:.5f}"
        )
    print("-" * 89)
    avg_cost = total_cost_all / len(results)
    print(f"Average Cost / Session: ${avg_cost:.5f} (Target: <= $0.10/session)")
    print(f"Total Cost for {len(results)} Sessions: ${total_cost_all:.5f}")
    print("=========================================================================================\n")


if __name__ == "__main__":
    asyncio.run(main())
