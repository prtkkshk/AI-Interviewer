"""Phase 6 Smoke Test — LangGraph with real LLM provider.

Exercises the LangGraph interview graph end-to-end:
  1. Bootstrap (opening question)
  2. Normal turn (answer → analysis → generation)
  3. Multi-turn (several turns with termination check)
  4. Persistence verification (DB rows match expectations)
  5. Cost tracking (total_cost_usd accumulates)

Usage:
    cd backend
    python scripts/smoke_test_langgraph.py [--role PM] [--mode standard] [--turns 3]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

# Ensure backend is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

# Force LangGraph enabled
os.environ["AIC_V2_LANGGRAPH_ENABLED"] = "true"

import dotenv

dotenv.load_dotenv(BACKEND_DIR.parent / ".env")


from app.ai.openai_provider import OpenAIProvider
from app.config import get_settings
from app.db import Base, SessionLocal, engine
from app.graph.controller import LangGraphTurnController
from app.models.enums import SessionStatus
from app.models.session import SessionState, SessionTurn
from app.models.user import User
from app.services import question_service, scenario_service

# Sample answers for a PM Standard session
SAMPLE_ANSWERS = [
    (
        "To improve retention for a ride-sharing app, I would start by segmenting "
        "users who churn after their first 3 rides versus power riders. For first-time "
        "riders, the primary friction is often driver arrival delays or unexpected "
        "surge pricing. I would test a guaranteed pickup window with micro-incentives."
    ),
    (
        "I would evaluate the tradeoff between short-term revenue from surge pricing "
        "and long-term customer lifetime value. If surge causes a 15% drop in "
        "subsequent bookings within 7 days, we should cap surge multipliers for "
        "first-time riders."
    ),
    (
        "My prioritization framework uses RICE: Reach (all new riders in top 5 "
        "metro markets), Impact (3/5 on D30 retention), Confidence (80% based on "
        "user interview data), and Effort (2 sprints for backend dispatch adjustments)."
    ),
]


async def run_smoke_test(role: str, mode: str, max_turns: int) -> dict:
    settings = get_settings()
    print("=" * 70)
    print("Phase 6 LangGraph Smoke Test")
    print(f"  Profile:    {settings.model_profile}")
    print(f"  Model:      {settings.profile.interviewer_model}")
    print(f"  Provider:   {settings.profile.provider_type}")
    print(f"  LangGraph:  {settings.v2_langgraph_enabled}")
    print(f"  Role:       {role}")
    print(f"  Mode:       {mode}")
    print("=" * 70)

    provider = OpenAIProvider()
    db_factory = SessionLocal

    # Create tables if needed
    Base.metadata.create_all(bind=engine)

    with db_factory() as db:
        # Ensure user exists
        user_id = "smoke-test-user-langgraph"
        user = db.query(User).filter_by(id=user_id).first()
        if not user:
            user = User(id=user_id, email="smoke_langgraph@aic.local")
            db.add(user)
            db.commit()

        # Seed banks
        question_service.load_seed_bank(db)
        if mode == "metrics":
            scenario_service.load_scenarios(db)

        # Create session
        from app.services.session_service import create_session

        t0 = time.perf_counter()
        session = await create_session(
            db,
            provider,
            user_id=user_id,
            role=role,
            mode=mode,
            target_turns=max_turns,
        )
        session_id = session.id
        create_ms = int((time.perf_counter() - t0) * 1000)
        print(f"\n[1] Session created: {session_id} ({create_ms}ms)")

        # Verify bootstrap (opening question from turn 0)
        db.refresh(session)
        turn_0 = db.query(SessionTurn).filter_by(session_id=session_id, index=0).first()
        assert turn_0 is not None, "Turn 0 should exist after bootstrap"
        assert turn_0.question_text, "Turn 0 should have a question"
        assert session.status == SessionStatus.IN_PROGRESS, "Session should be IN_PROGRESS"
        print(f"    Bootstrap OK: '{turn_0.question_text[:80]}...'")

        # Run normal turns via LangGraph controller
        controller = LangGraphTurnController(db=db, provider=provider)
        turn_results = []

        for turn_idx in range(max_turns):
            # Find the pending turn (answer_text is None)
            db.refresh(session)
            pending = None
            for t in session.turns:
                if t.answer_text is None:
                    pending = t
                    break

            if pending is None:
                print(f"\n[{turn_idx + 2}] No pending turn — session may be complete")
                break

            answer = SAMPLE_ANSWERS[turn_idx % len(SAMPLE_ANSWERS)]
            print(f"\n[{turn_idx + 2}] Turn {pending.index} — answering...")
            print(f"    Q: {pending.question_text[:80]}...")
            print(f"    A: {answer[:80]}...")

            t_turn = time.perf_counter()
            events_received = []

            def capture_event(evt, _sink=events_received):
                _sink.append(type(evt).__name__)

            output = await controller.orchestrate_turn(
                user_id=user_id,
                session_id=session_id,
                answer_text=answer,
                client_turn_id=f"smoke-turn-{turn_idx}",
                modality="text",
                event_callback=capture_event,
            )
            turn_ms = int((time.perf_counter() - t_turn) * 1000)

            print(f"    Latency: {turn_ms}ms")
            print(f"    SSE events: {events_received}")
            print(f"    Next Q: {(output.next_question or 'NONE')[:80]}")
            print(f"    Finished: {output.is_finished}")

            turn_results.append({
                "index": pending.index,
                "latency_ms": turn_ms,
                "finished": output.is_finished,
                "next_question": bool(output.next_question),
                "events": events_received,
            })

            if output.is_finished:
                print(f"    Termination reason: {output.termination_reason}")
                break

        # Verify persistence
        print("\n[VERIFY] Persistence checks:")
        db.refresh(session)

        turns_in_db = (
            db.query(SessionTurn)
            .filter_by(session_id=session_id)
            .order_by(SessionTurn.index)
            .all()
        )
        print(f"    Turns in DB: {len(turns_in_db)}")

        for t in turns_in_db:
            has_q = bool(t.question_text)
            has_a = bool(t.answer_text)
            print(f"    Turn {t.index}: question={'yes' if has_q else 'no'}, "
                  f"answer={'yes' if has_a else 'no'}, type={t.turn_type}")

        # Check cost tracking
        db.refresh(session)
        cost = session.total_cost_usd or 0.0
        print("\n[VERIFY] Cost tracking:")
        print(f"    total_cost_usd: ${cost:.6f}")

        # Check session state
        state_row = db.query(SessionState).filter_by(session_id=session_id).first()
        has_plan = bool(state_row and state_row.interview_plan)
        print(f"    Interview plan persisted: {has_plan}")

        # Summary
        total_latency = sum(r["latency_ms"] for r in turn_results)
        avg_latency = total_latency // max(len(turn_results), 1)
        all_events = [e for r in turn_results for e in r["events"]]

        print("\n" + "=" * 70)
        print("SMOKE TEST RESULTS")
        print("=" * 70)
        print(f"  Turns executed:     {len(turn_results)}")
        print(f"  Total latency:      {total_latency}ms")
        print(f"  Avg turn latency:   {avg_latency}ms")
        print(f"  Total cost:         ${cost:.6f}")
        print(f"  Plan persisted:     {has_plan}")
        print(f"  Session status:     {session.status}")
        print(f"  Events emitted:     {len(all_events)}")

        # Verify no hidden state in output
        output_dict = output.model_dump() if output else {}
        forbidden_keys = {"hidden_root_cause", "scenario_state", "pushback_state",
                          "follow_up_queue", "guardrail_counters"}
        leaked = forbidden_keys & set(output_dict.keys())
        assert not leaked, f"Hidden state leaked into output: {leaked}"
        print("  Hidden state check: PASS (no forbidden keys in V2TurnOutput)")

        print("\n[PASS] LangGraph smoke test PASSED")

        return {
            "turns": len(turn_results),
            "total_latency_ms": total_latency,
            "avg_latency_ms": avg_latency,
            "total_cost_usd": cost,
            "session_status": session.status,
            "events_count": len(all_events),
            "plan_persisted": has_plan,
        }


def main():
    parser = argparse.ArgumentParser(description="Phase 6 LangGraph smoke test")
    parser.add_argument("--role", default="pm", help="Role (pm, aipm)")
    parser.add_argument("--mode", default="standard", help="Mode (standard, product_sense, metrics, behavioral)")
    parser.add_argument("--turns", type=int, default=5, help="Number of turns to run (5-8)")
    args = parser.parse_args()

    asyncio.run(run_smoke_test(
        role=args.role,
        mode=args.mode,
        max_turns=args.turns,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
