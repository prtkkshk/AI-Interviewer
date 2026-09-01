"""Phase 10 scoring-consistency harness (design.md s8.4, .agents/skills/run-eval-harness/SKILL.md).

Runs every case in tests/regression/consistency_set.yaml three times against the LIVE model
with a pinned seed, through the real evaluation pipeline (app.services.evaluation_service.
run_evaluation_pipeline -- the same code path production uses, not a reimplementation), and
writes a per-dimension report to docs/eval-reports/.

Sigma is computed the way .agents/skills/run-eval-harness/SKILL.md defines it: standard
deviation ACROSS THE REPEATED RUNS OF THE SAME INPUT, per case, then averaged per dimension.
(Pooling every case's scores into one bucket per dimension would make sigma meaningless here,
since strong/adequate/weak cases are deliberately built to score differently from each other --
that's signal, not noise.) Mean is the sanity-only pooled average across every case (SKILL.md:
"sanity only", not gated). Band-hit is the % of case-runs landing within +/-1 of that case's
expected band.

Usage (from backend/):
    .venv/Scripts/python scripts/eval_consistency.py [--label NAME] [--runs N]

Needs Ollama running with the configured model pulled (AIC_MODEL_PROFILE env var, default
"fast"). Takes ~20-40 minutes on a CPU-only 12 GB machine for the full ~25-case x 3-run set.
Uses a throwaway in-memory database -- it never touches your real interview history.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import yaml
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ai.mock import MockProvider  # noqa: E402
from app.ai.ollama import OllamaProvider  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import Base  # noqa: E402
from app.models.enums import Mode, SessionStatus  # noqa: E402
from app.models.evaluation import EvaluationJob, EvaluationResult, GuardrailFlag  # noqa: E402
from app.models.session import InterviewSession, SessionTurn  # noqa: E402
from app.models.user import User  # noqa: E402
from app.services.evaluation_service import run_evaluation_pipeline  # noqa: E402

SEED_BASE = 20261010
DEFAULT_RUNS = 3
BAND_CENTER = {"strong": 5, "adequate": 3, "weak": 1}  # empty/off_topic expect abstention

BACKEND_DIR = Path(__file__).resolve().parent.parent
CONSISTENCY_SET = BACKEND_DIR / "tests" / "regression" / "consistency_set.yaml"
REPORT_DIR = BACKEND_DIR.parent / "docs" / "eval-reports"
HARNESS_USER_ID = "eval-consistency-harness-user0"


def load_cases() -> list[dict]:
    data = yaml.safe_load(CONSISTENCY_SET.read_text(encoding="utf-8"))
    return data["cases"]


def build_throwaway_db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, future=True)
    db = factory()
    db.add(
        User(id=HARNESS_USER_ID, email="eval-consistency@localhost", display_name="Eval Harness")
    )
    db.commit()
    return db


async def run_one(db, provider, case: dict, seed: int) -> tuple[list[EvaluationResult], int, int]:
    session_id = uuid4().hex
    session = InterviewSession(
        id=session_id,
        user_id=HARNESS_USER_ID,
        role=case["role"],
        mode=case.get("mode", Mode.STANDARD),
        status=SessionStatus.COMPLETED,
        target_turns=1,
    )
    db.add(session)
    db.add(
        SessionTurn(
            id=uuid4().hex,
            session_id=session_id,
            user_id=HARNESS_USER_ID,
            index=0,
            turn_type="main",
            question_text=case["question"],
            answer_text=case["answer"],
        )
    )
    db.flush()
    db.add(EvaluationJob(session_id=session_id, user_id=HARNESS_USER_ID))
    db.commit()

    await run_evaluation_pipeline(session_id, HARNESS_USER_ID, db, provider, seed=seed)

    results = db.query(EvaluationResult).filter_by(session_id=session_id).all()
    unverified = (
        db.query(GuardrailFlag).filter_by(session_id=session_id, type="evidence_unverified").count()
    )
    scoring_errors = (
        db.query(GuardrailFlag)
        .filter_by(session_id=session_id, type="dimension_scoring_error")
        .count()
    )
    return results, unverified, scoring_errors


async def main(label: str, runs: int) -> Path:
    settings = get_settings()
    provider_type = settings.profile.provider_type
    if provider_type == "openai":
        from app.ai.openai_provider import OpenAIProvider

        provider = OpenAIProvider()
    elif provider_type == "mock":
        provider = MockProvider()
    else:
        provider = OllamaProvider()

    health = await provider.health()
    if not health.get("ok"):
        raise SystemExit(
            f"Provider ({settings.model_profile}) isn't ready: {health}. "
            "Check your configuration or environment variables."
        )

    cases = load_cases()
    db = build_throwaway_db()

    # (case_id, dimension) -> scores across this case's repeated runs -- the unit sigma is
    # actually defined over.
    case_dim_scores: dict[tuple[str, str], list[int]] = defaultdict(list)
    per_dim_pooled_scores: dict[str, list[int]] = defaultdict(list)  # sanity-only mean
    per_dim_hits: dict[str, list[bool]] = defaultdict(list)
    per_dim_abstains: dict[str, list[bool]] = defaultdict(list)
    unverified_total = 0
    scoring_error_total = 0

    total = len(cases) * runs
    done = 0
    for case in cases:
        expected_band = case["expected_band"]
        expected_center = BAND_CENTER.get(expected_band)  # None for empty/off_topic
        for run_index in range(1, runs + 1):
            done += 1
            print(f"[{done}/{total}] {case['id']} (run {run_index}/{runs})...", flush=True)
            results, unverified, scoring_errors = await run_one(
                db, provider, case, seed=SEED_BASE + run_index
            )
            unverified_total += unverified
            scoring_error_total += scoring_errors

            for r in results:
                per_dim_abstains[r.dimension].append(r.abstained)
                if r.abstained:
                    hit = expected_center is None
                else:
                    per_dim_pooled_scores[r.dimension].append(r.score)
                    case_dim_scores[(case["id"], r.dimension)].append(r.score)
                    hit = expected_center is not None and abs(r.score - expected_center) <= 1
                per_dim_hits[r.dimension].append(hit)

    # sigma per dimension = mean of per-case sigmas (each computed across that case's own runs)
    per_dim_case_sigmas: dict[str, list[float]] = defaultdict(list)
    for (_case_id, dim), scores in case_dim_scores.items():
        if len(scores) >= 2:
            per_dim_case_sigmas[dim].append(statistics.pstdev(scores))

    return write_report(
        label=label,
        runs=runs,
        num_cases=len(cases),
        per_dim_pooled_scores=per_dim_pooled_scores,
        per_dim_case_sigmas=per_dim_case_sigmas,
        per_dim_hits=per_dim_hits,
        per_dim_abstains=per_dim_abstains,
        unverified_total=unverified_total,
        scoring_error_total=scoring_error_total,
    )


def write_report(
    *,
    label: str,
    runs: int,
    num_cases: int,
    per_dim_pooled_scores: dict[str, list[int]],
    per_dim_case_sigmas: dict[str, list[float]],
    per_dim_hits: dict[str, list[bool]],
    per_dim_abstains: dict[str, list[bool]],
    unverified_total: int,
    scoring_error_total: int,
) -> Path:
    settings = get_settings()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    suffix = f"-{label}" if label else ""
    path = REPORT_DIR / f"{date}{suffix}.md"

    lines = [
        f"# Eval consistency report -- {date}{f' ({label})' if label else ''}",
        "",
        f"`{num_cases}` cases x `{runs}` runs each, pinned seed base `{SEED_BASE}`, "
        f"model profile `{settings.model_profile}` (`{settings.resolved_model_name}`).",
        "",
        "sigma is the mean, across cases, of each case's own standard deviation over its "
        f"{runs} repeated runs -- not pooled across different cases (see module docstring).",
        "",
        "| Dimension | mean (sanity only) | sigma | band-hit | abstain% | n |",
        "|---|---|---|---|---|---|",
    ]

    all_dims = sorted(set(per_dim_hits) | set(per_dim_pooled_scores))
    for dim in all_dims:
        scores = per_dim_pooled_scores.get(dim, [])
        case_sigmas = per_dim_case_sigmas.get(dim, [])
        hits = per_dim_hits.get(dim, [])
        abstains = per_dim_abstains.get(dim, [])

        mean = f"{statistics.mean(scores):.2f}" if scores else "n/a"
        sigma = f"{statistics.mean(case_sigmas):.2f}" if case_sigmas else "n/a"
        band_hit = f"{100 * sum(hits) / len(hits):.0f}%" if hits else "n/a"
        abstain_pct = f"{100 * sum(abstains) / len(abstains):.0f}%" if abstains else "n/a"
        lines.append(f"| {dim} | {mean} | {sigma} | {band_hit} | {abstain_pct} | {len(hits)} |")

    lines += [
        "",
        f"**Evidence-hallucination rate (unverified quotes dropped): {unverified_total}** "
        "(target: exactly 0 -- if this is nonzero, stop and report it, do not re-run hoping "
        "for a better number).",
        f"Dimension-scoring errors (malformed model output after repair, abstained instead of "
        f"failing the job): {scoring_error_total}.",
        "",
        "Gate (.agents/skills/run-eval-harness/SKILL.md): per-dimension sigma <= 0.5, "
        "band-hit >= 80%, unverified == 0.",
    ]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--label", default="", help="Optional label appended to the report filename."
    )
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="Runs per case (default 3).")
    args = parser.parse_args()
    asyncio.run(main(args.label, args.runs))
