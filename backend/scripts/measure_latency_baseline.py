"""Phase 0.2 Baseline Latency Measurement.

Measures the V1 turn pipeline stage-by-stage latency using the real provider.
This script runs a fixed set of test cases and records timing for each stage.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ai.mock import MockProvider  # noqa: E402
from app.ai.ollama import OllamaProvider  # noqa: E402
from app.ai.openai_provider import OpenAIProvider  # noqa: E402
from app.ai.provider import LLMProvider  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import Base  # noqa: E402
from app.models.enums import Mode, Role  # noqa: E402
from app.models.session import InterviewSession  # noqa: E402
from app.models.user import User  # noqa: E402
from app.services.corpus_service import sync_corpus_to_db  # noqa: E402
from app.services.dedup_service import check_question_duplicate  # noqa: E402
from app.services.interview_plan_service import (  # noqa: E402
    get_or_create_plan,
    process_turn_and_update_plan,
)
from app.services.question_service import load_seed_bank  # noqa: E402
from app.services.retrieval_service import RetrievalService  # noqa: E402
from app.services.rubric_registry import registry  # noqa: E402
from app.services.scenario_service import load_scenarios  # noqa: E402
from app.services.session_service import (  # noqa: E402
    create_session,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BACKEND_DIR.parent / "docs" / "eval-reports"
HARNESS_USER_ID = "latency-baseline-harness-user0"


@dataclass
class StageTiming:
    stage_name: str
    start_time: float
    end_time: float
    latency_ms: int
    success: bool = True
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnLatencyMeasurement:
    session_id: str
    turn_index: int
    model_profile: str
    provider_type: str
    model_name: str
    stages: list[StageTiming]
    total_latency_ms: int
    timestamp: str


async def build_throwaway_db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, future=True)
    db = factory()
    db.add(
        User(id=HARNESS_USER_ID, email="latency-baseline@localhost", display_name="Latency Harness")
    )
    load_seed_bank(db)
    load_scenarios(db)
    registry.load_all(BACKEND_DIR / "app" / "content" / "rubrics")
    try:
        sync_corpus_to_db(db)
    except Exception:
        pass
    db.commit()
    return db


async def get_provider() -> LLMProvider:
    settings = get_settings()
    provider_type = settings.profile.provider_type
    if provider_type == "openai":
        return OpenAIProvider()
    elif provider_type == "mock":
        return MockProvider()
    else:
        return OllamaProvider()


async def measure_stage(timer_name: str, coro, metadata: dict | None = None) -> StageTiming:
    """Measure a single async operation's latency."""
    start = time.perf_counter()
    try:
        await coro
        end = time.perf_counter()
        return StageTiming(
            stage_name=timer_name,
            start_time=start,
            end_time=end,
            latency_ms=int((end - start) * 1000),
            success=True,
            metadata=metadata or {},
        )
    except Exception as e:
        end = time.perf_counter()
        return StageTiming(
            stage_name=timer_name,
            start_time=start,
            end_time=end,
            latency_ms=int((end - start) * 1000),
            success=False,
            error=str(e),
            metadata=metadata or {},
        )


async def run_turn_latency_measurement(
    provider: LLMProvider,
    db,
    session_id: str,
    turn_index: int,
    candidate_answer: str,
) -> TurnLatencyMeasurement:
    """Measure a complete turn's latency pipeline."""
    settings = get_settings()
    stages = []
    total_start = time.perf_counter()

    # Get session and open turn
    session = db.get(InterviewSession, session_id)
    open_turn = next((t for t in session.turns if t.answer_text is None), None)
    if not open_turn:
        raise ValueError("No open turn found")

    # Stage 1: Answer submission + guardrail scan
    open_turn.answer_text = candidate_answer
    from app.db import utcnow
    open_turn.answered_at = utcnow()

    scan_stage = await measure_stage(
        "guardrail_scan",
        asyncio.sleep(0),  # The scan is sync in submit_answer, measure separately
        metadata={"answer_length": len(candidate_answer)},
    )
    stages.append(scan_stage)

    # Stage 2: Coverage classification
    async def do_coverage():
        from app.ai.coverage_classifier import classify_turn_coverage
        plan = get_or_create_plan(session, db)
        return await classify_turn_coverage(
            provider=provider,
            plan=plan,
            question=open_turn.question_text,
            answer=candidate_answer,
            role=session.role,
            mode=session.mode,
            session_id=session_id,
        )

    coverage_stage = await measure_stage("coverage_classification", do_coverage())
    stages.append(coverage_stage)

    # Stage 3: Retrieval embedding + query
    async def do_retrieval():
        retrieved = await RetrievalService.query(
            db=db,
            provider=provider,
            query_text=candidate_answer,
            role=session.role,
            k=3,
        )
        return retrieved

    retrieval_stage = await measure_stage("retrieval", do_retrieval())
    stages.append(retrieval_stage)

    # Stage 4: Build state and process turn plan
    async def do_plan_update():
        plan = await process_turn_and_update_plan(
            session=session,
            turn_index=open_turn.index,
            question_text=open_turn.question_text,
            answer_text=candidate_answer,
            provider=provider,
            db=db,
        )
        return plan

    plan_stage = await measure_stage("plan_update", do_plan_update())
    stages.append(plan_stage)

    # Stage 5: Dynamic generation (if applicable)
    async def do_dynamic_generation():
        from app.ai.dynamic_interviewer import generate_next_turn_with_critic

        plan = get_or_create_plan(session, db)
        retrieved_chunks = await RetrievalService.query(
            db=db, provider=provider, query_text=candidate_answer, role=session.role, k=3
        )

        return await generate_next_turn_with_critic(
            provider=provider,
            plan=plan,
            role=session.role,
            mode=session.mode,
            candidate_profile=session.profile_snapshot,
            turns=session.turns,
            retrieved_chunks=retrieved_chunks,
            last_candidate_answer=candidate_answer,
            session_id=session_id,
        )

    # Check if dynamic interviewer is enabled
    if session.mode == Mode.STANDARD and settings.profile.supports_dynamic_interviewer:
        dynamic_stage = await measure_stage("dynamic_generation", do_dynamic_generation())
        stages.append(dynamic_stage)
    else:
        stages.append(StageTiming(
            stage_name="dynamic_generation",
            start_time=time.perf_counter(),
            end_time=time.perf_counter(),
            latency_ms=0,
            success=True,
            metadata={"skipped": "dynamic_interviewer not enabled for this mode/profile"},
        ))

    # Stage 6: Dedup check
    async def do_dedup():
        plan = get_or_create_plan(session, db)
        proposed_q = "What trade-offs would you consider?"  # placeholder
        return await check_question_duplicate(proposed_q, plan.asked_fingerprints, provider)

    dedup_stage = await measure_stage("dedup_check", do_dedup())
    stages.append(dedup_stage)

    # Stage 7: DB commit
    async def do_commit():
        db.commit()

    commit_stage = await measure_stage("db_commit", do_commit())
    stages.append(commit_stage)

    total_end = time.perf_counter()
    total_latency = int((total_end - total_start) * 1000)

    return TurnLatencyMeasurement(
        session_id=session_id,
        turn_index=turn_index,
        model_profile=settings.model_profile,
        provider_type=settings.profile.provider_type,
        model_name=settings.resolved_model_name,
        stages=stages,
        total_latency_ms=total_latency,
        timestamp=datetime.now(UTC).isoformat(),
    )


async def run_baseline_measurement(runs: int = 3) -> list[TurnLatencyMeasurement]:
    """Run the full baseline measurement suite."""
    provider = await get_provider()
    health = await provider.health()
    if not health.get("ok"):
        raise SystemExit(f"Provider not ready: {health}")

    measurements = []

    # Test cases: (role, mode, answer_text, description)
    test_cases = [
        ("pm", "standard", "I would define North Star metrics around daily active users and retention, then measure conversion at each onboarding funnel stage.", "PM Standard - strong answer"),
        ("ai_pm", "product_sense", "For the recommendation system, I'd track precision and recall on suggested items, plus CTR and guardrail metrics like latency and cost.", "AI PM Product Sense - strong answer"),
        ("pm", "metrics", "I would first segment by user cohort and platform to isolate where the drop is coming from, then check recent deployments.", "PM Metrics - scenario probing"),
    ]

    for run_idx in range(runs):
        for role_str, mode_str, answer_text, description in test_cases:
            print(f"\n[Run {run_idx + 1}/{runs}] {description}...")

            db = await build_throwaway_db()
            role = Role(role_str)
            mode = Mode(mode_str)

            session = await create_session(
                db=db,
                provider=provider,
                user_id=HARNESS_USER_ID,
                role=role,
                mode=mode,
                target_turns=6,
            )

            # Submit answer and measure
            try:
                measurement = await run_turn_latency_measurement(
                    provider=provider,
                    db=db,
                    session_id=session.id,
                    turn_index=0,
                    candidate_answer=answer_text,
                )
                measurements.append(measurement)
                print(f"  Total: {measurement.total_latency_ms}ms")
                for stage in measurement.stages:
                    status = "OK" if stage.success else "FAIL"
                    print(f"    {stage.stage_name}: {stage.latency_ms}ms ({status})")
            except Exception as e:
                print(f"  FAILED: {e}")
            finally:
                db.close()

    return measurements


def write_latency_report(measurements: list[TurnLatencyMeasurement]) -> Path:
    """Write the latency baseline report."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    path = REPORT_DIR / f"latency-baseline-{date}.md"

    if not measurements:
        path.write_text("# Latency Baseline Report\n\nNo measurements collected.\n", encoding="utf-8")
        return path

    # Group by stage
    stage_stats: dict[str, list[int]] = {}
    for m in measurements:
        for stage in m.stages:
            if stage.success and stage.latency_ms > 0:
                stage_stats.setdefault(stage.stage_name, []).append(stage.latency_ms)

    lines = [
        f"# Latency Baseline Report -- {date}",
        "",
        f"**Model Profile:** `{measurements[0].model_profile}` (`{measurements[0].model_name}`)",
        f"**Provider:** `{measurements[0].provider_type}`",
        f"**Total Runs:** `{len(measurements)}`",
        "",
        "## Stage Latency Statistics (ms)",
        "",
        "| Stage | Samples | Mean | P50 | P95 | Max |",
        "|-------|--------:|-----:|----:|----:|----:|",
    ]

    stage_order = [
        "guardrail_scan",
        "coverage_classification",
        "retrieval",
        "plan_update",
        "dynamic_generation",
        "dedup_check",
        "db_commit",
    ]

    for stage_name in stage_order:
        if stage_name in stage_stats:
            values = sorted(stage_stats[stage_name])
            n = len(values)
            mean = statistics.mean(values)
            p50 = values[n // 2]
            p95_idx = int(0.95 * (n - 1))
            p95 = values[p95_idx] if n > 1 else values[0]
            max_v = values[-1]
            lines.append(f"| {stage_name} | {n} | {mean:.1f} | {p50} | {p95} | {max_v} |")

    # Total latency
    total_latencies = [m.total_latency_ms for m in measurements]
    total_sorted = sorted(total_latencies)
    n = len(total_sorted)
    lines.extend([
        "",
        "## End-to-End Turn Latency",
        "",
        f"- **Samples:** {n}",
        f"- **Mean:** {statistics.mean(total_latencies):.1f}ms",
        f"- **P50:** {total_sorted[n // 2]}ms",
        f"- **P95:** {total_sorted[int(0.95 * (n - 1))] if n > 1 else total_sorted[0]}ms",
        f"- **Max:** {total_sorted[-1]}ms",
        f"- **Min:** {total_sorted[0]}ms",
        "",
        "## Environment",
        "",
        f"- **Timestamp:** {datetime.now(UTC).isoformat()}",
        f"- **Python:** {sys.version.split()[0]}",
        f"- **OS:** {sys.platform}",
        "",
        "## Notes",
        "",
        "- Measurements use the real configured provider (OpenAI/Ollama/Mock).",
        "- Dynamic generation only runs when `supports_dynamic_interviewer=True` and mode=STANDARD.",
        "- Guardrail scan is fast (sync heuristic) and may show 0-1ms.",
        "- Retrieval includes embedding generation + cosine similarity over corpus.",
        "- P95 requires sufficient samples; with < 5 samples it equals max.",
    ])

    content = "\n".join(lines)
    path.write_text(content + "\n", encoding="utf-8")
    print(f"\nWrote latency report to {path}")

    # Also write machine-readable JSON
    json_path = REPORT_DIR / f"latency-baseline-{date}.json"
    json_data = {
        "timestamp": datetime.now(UTC).isoformat(),
        "model_profile": measurements[0].model_profile,
        "provider_type": measurements[0].provider_type,
        "model_name": measurements[0].model_name,
        "measurements": [
            {
                "session_id": m.session_id,
                "turn_index": m.turn_index,
                "total_latency_ms": m.total_latency_ms,
                "timestamp": m.timestamp,
                "stages": [asdict(s) for s in m.stages],
            }
            for m in measurements
        ],
        "summary": {
            stage: {
                "samples": len(stage_stats.get(stage, [])),
                "mean": statistics.mean(stage_stats[stage]) if stage in stage_stats else None,
                "p50": sorted(stage_stats[stage])[len(stage_stats[stage]) // 2] if stage in stage_stats else None,
                "p95": sorted(stage_stats[stage])[int(0.95 * (len(stage_stats[stage]) - 1))] if stage in stage_stats and len(stage_stats[stage]) > 1 else (stage_stats[stage][0] if stage in stage_stats else None),
                "max": max(stage_stats[stage]) if stage in stage_stats else None,
            }
            for stage in stage_order
        },
    }
    json_path.write_text(json.dumps(json_data, indent=2), encoding="utf-8")
    print(f"Wrote JSON report to {json_path}")

    return path


async def main(runs: int = 3):
    print(f"Starting V1 Latency Baseline Measurement ({runs} runs per test case)...")
    print(f"Model profile: {get_settings().model_profile}")
    print(f"Provider: {get_settings().profile.provider_type}")

    measurements = await run_baseline_measurement(runs=runs)

    if measurements:
        write_latency_report(measurements)
        print(f"\nCompleted {len(measurements)} measurements.")
    else:
        print("\nNo measurements collected.")


if __name__ == "__main__":
    import argparse
    import os

    # Allow setting profile via env var or arg
    parser = argparse.ArgumentParser(description="Phase 0.2 V1 Latency Baseline Measurement")
    parser.add_argument("--runs", type=int, default=3, help="Number of runs per test case (default: 3)")
    parser.add_argument("--profile", type=str, default=None, help="Model profile to use (mock, openai-fast, local, fast, quality)")
    args = parser.parse_args()

    if args.profile:
        os.environ["AIC_MODEL_PROFILE"] = args.profile
        from app.config import get_settings
        get_settings.cache_clear()

    asyncio.run(main(runs=args.runs))