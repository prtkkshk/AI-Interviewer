"""Phase 6.1 — Per-Component Latency Diagnostic.

Instruments the LangGraph turn pipeline with timing hooks to identify
EXACTLY where the 90s/turn latency comes from.

Reports per turn:
  - Number and latency of every LLM chat call (with model / prompt_name)
  - Number and latency of every embed call
  - Whether any schema-repair retry fired (2nd LLM call on same prompt)
  - Whether the critic forced a regeneration loop
  - Whether dedup triggered extra embed calls
  - Retrieval timing
  - DB commit timing
  - Wall-clock breakdown per graph node (approximated)
  - Total token usage per turn

Does NOT change any architecture or behavior.

Usage:
    cd backend
    python scripts/diagnose_latency.py [--turns 3]
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

os.environ["AIC_V2_LANGGRAPH_ENABLED"] = "true"

import dotenv

dotenv.load_dotenv(BACKEND_DIR.parent / ".env")

# ─────────────────────────────────────────────────────────────────────────────
# Patch instrumented_call to record timing BEFORE importing everything else.
# We inject a thin wrapper around provider.chat() and provider.embed() that
# writes to a call log. This is purely additive — no logic changed.
# ─────────────────────────────────────────────────────────────────────────────

_CALL_LOG: list[dict] = []       # per-script run
_TURN_CALL_LOG: list[dict] = []  # reset per turn


def _reset_turn_log():
    global _TURN_CALL_LOG
    _TURN_CALL_LOG = []


def _log_call(entry: dict):
    _CALL_LOG.append(entry)
    _TURN_CALL_LOG.append(entry)


# Patch OpenAIProvider.chat and .embed with timing wrappers
from app.ai import openai_provider as _oai_mod
from app.ai.provider import LLMResponse

_original_chat = _oai_mod.OpenAIProvider.chat
_original_embed = _oai_mod.OpenAIProvider.embed


async def _patched_chat(self, messages, *, temperature, json_schema=None,
                        max_tokens=None, timeout_s=None, seed=None,
                        prompt_name=None, call_type=None, model=None, **kwargs):
    t0 = time.perf_counter()
    result: LLMResponse = await _original_chat(
        self, messages,
        temperature=temperature, json_schema=json_schema,
        max_tokens=max_tokens, timeout_s=timeout_s, seed=seed,
        prompt_name=prompt_name, call_type=call_type, model=model, **kwargs
    )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    resolved = model or self._resolve_model(prompt_name=prompt_name, call_type=call_type)
    _log_call({
        "kind": "chat",
        "prompt_name": prompt_name or "(none)",
        "call_type": call_type or "(none)",
        "model": resolved,
        "latency_ms": elapsed_ms,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "cost_usd": result.cost_usd,
        "repaired": result.repaired,
        "t0": t0,
    })
    return result


async def _patched_embed(self, texts, *, model=None):
    t0 = time.perf_counter()
    result = await _original_embed(self, texts, model=model)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    _log_call({
        "kind": "embed",
        "prompt_name": "embed",
        "call_type": "embedding",
        "model": model or self._resolve_model(call_type="embedding"),
        "latency_ms": elapsed_ms,
        "num_texts": len(texts),
        "prompt_tokens": None,
        "completion_tokens": None,
        "cost_usd": 0.0,
        "repaired": False,
        "t0": t0,
    })
    return result


_oai_mod.OpenAIProvider.chat = _patched_chat
_oai_mod.OpenAIProvider.embed = _patched_embed

# ─────────────────────────────────────────────────────────────────────────────
# Wrap every LangGraph node with a timing shim.
# ─────────────────────────────────────────────────────────────────────────────

_NODE_LOG: list[dict] = []
_TURN_NODE_LOG: list[dict] = []


def _reset_node_log():
    global _TURN_NODE_LOG
    _TURN_NODE_LOG = []


def _log_node(entry: dict):
    _NODE_LOG.append(entry)
    _TURN_NODE_LOG.append(entry)


from app.graph import nodes as _nodes_mod

_NODES_TO_INSTRUMENT = [
    "load_validate_session",
    "bootstrap_generate",
    "bootstrap_persist",
    "resolve_turn",
    "analyze_answer",
    "apply_coverage",
    "update_difficulty",
    "update_budget",
    "plan_next",
    "check_termination",
    "finalize_termination",
    "build_generation_context",
    "generate_question",
    "validate_question",
    "increment_attempt",
    "record_fingerprint",
    "fallback_question",
    "persist_next_question",
    "persist_turn",
]


def _make_timed_node(name: str, original_fn):
    import functools

    @functools.wraps(original_fn)
    async def timed(state, **kwargs):
        t0 = time.perf_counter()
        result = await original_fn(state, **kwargs)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        _log_node({"node": name, "latency_ms": elapsed_ms, "t0": t0})
        return result

    return timed


for _node_name in _NODES_TO_INSTRUMENT:
    _orig = getattr(_nodes_mod, _node_name, None)
    if _orig is not None:
        setattr(_nodes_mod, _node_name, _make_timed_node(_node_name, _orig))

# Also patch increment_attempt in the build module
from app.graph import build as _build_mod

if hasattr(_build_mod, "increment_attempt"):
    _build_mod.increment_attempt = _make_timed_node(
        "increment_attempt", _build_mod.increment_attempt
    )

# Force graph recompile with patched nodes
import importlib

importlib.reload(_build_mod)

# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test sample answers
# ─────────────────────────────────────────────────────────────────────────────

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


def _print_turn_report(turn_idx: int, turn_ms: int, call_log: list[dict], node_log: list[dict]):
    """Print a structured latency breakdown for one turn."""
    chat_calls = [c for c in call_log if c["kind"] == "chat"]
    embed_calls = [c for c in call_log if c["kind"] == "embed"]

    total_chat_ms = sum(c["latency_ms"] for c in chat_calls)
    total_embed_ms = sum(c["latency_ms"] for c in embed_calls)
    total_prompt_tokens = sum(c["prompt_tokens"] or 0 for c in chat_calls)
    total_completion_tokens = sum(c["completion_tokens"] or 0 for c in chat_calls)
    total_cost = sum(c["cost_usd"] for c in chat_calls)
    repairs = [c for c in chat_calls if c["repaired"]]

    print(f"\n{'='*70}")
    print(f"TURN {turn_idx} — LATENCY BREAKDOWN  (wall={turn_ms}ms)")
    print(f"{'='*70}")

    # ── Node timing ──────────────────────────────────────────────────────────
    print("\n  [NODES] per-graph-node wall time:")
    for n in node_log:
        bar = "=" * max(1, n["latency_ms"] // 1000)
        print(f"    {n['node']:30s}  {n['latency_ms']:6d}ms  {bar}")

    # ── Chat calls ───────────────────────────────────────────────────────────
    print(f"\n  [LLM CHAT] {len(chat_calls)} call(s), total={total_chat_ms}ms")
    for i, c in enumerate(chat_calls, 1):
        repaired_flag = " *** REPAIRED" if c["repaired"] else ""
        print(
            f"    #{i:2d} {c['prompt_name']:30s}  model={c['model']:20s}  "
            f"{c['latency_ms']:6d}ms  "
            f"in={c['prompt_tokens'] or '?':>6}tok  "
            f"out={c['completion_tokens'] or '?':>5}tok  "
            f"${c['cost_usd']:.5f}{repaired_flag}"
        )

    # ── Embed calls ──────────────────────────────────────────────────────────
    print(f"\n  [EMBED]   {len(embed_calls)} call(s), total={total_embed_ms}ms")
    for i, c in enumerate(embed_calls, 1):
        print(
            f"    #{i:2d} {c['model']:30s}  n_texts={c['num_texts']}  {c['latency_ms']:6d}ms"
        )

    # ── Repairs / retries ────────────────────────────────────────────────────
    if repairs:
        print(f"\n  *** SCHEMA REPAIR fired {len(repairs)} time(s):")
        for r in repairs:
            print(f"      prompt={r['prompt_name']}  model={r['model']}")

    # ── Critic regenerations ─────────────────────────────────────────────────
    regen_nodes = [n for n in node_log if n["node"] == "increment_attempt"]
    if regen_nodes:
        print(f"\n  *** CRITIC REGENERATION loop ran {len(regen_nodes)} time(s)")

    # ── Fallback activations ─────────────────────────────────────────────────
    fallback_nodes = [n for n in node_log if n["node"] == "fallback_question"]
    if fallback_nodes:
        print("\n  *** FALLBACK QUESTION activated (generation/critic failed)")

    # ── Accounting ───────────────────────────────────────────────────────────
    print(f"\n  [TOKENS]  prompt={total_prompt_tokens}  completion={total_completion_tokens}  "
          f"total={total_prompt_tokens+total_completion_tokens}")
    print(f"  [COST]    ${total_cost:.5f}")

    # ── Time budget breakdown ────────────────────────────────────────────────
    unaccounted_ms = max(0, turn_ms - total_chat_ms - total_embed_ms)
    print("\n  [TIME BUDGET]")
    print(f"    LLM chat time:   {total_chat_ms:6d}ms  ({100*total_chat_ms//max(turn_ms,1):3d}%)")
    print(f"    Embed time:      {total_embed_ms:6d}ms  ({100*total_embed_ms//max(turn_ms,1):3d}%)")
    print(f"    Other (DB/CPU):  {unaccounted_ms:6d}ms  ({100*unaccounted_ms//max(turn_ms,1):3d}%)")
    print(f"    TOTAL wall:      {turn_ms:6d}ms")


async def run_diagnostic(max_turns: int = 3):
    from app.ai.openai_provider import OpenAIProvider
    from app.config import get_settings
    from app.db import Base, SessionLocal, engine
    from app.graph.controller import LangGraphTurnController
    from app.models.session import SessionTurn
    from app.models.user import User
    from app.services import question_service
    from app.services.session_service import create_session

    settings = get_settings()
    print("=" * 70)
    print("Phase 6.1  LangGraph Latency Diagnostic")
    print(f"  Profile:            {settings.model_profile}")
    print(f"  TurnAnalyzer:       {settings.v2_turn_analyzer_enabled}")
    print(f"  Planner:            {settings.v2_planner_enabled}")
    print(f"  Difficulty:         {settings.v2_difficulty_enabled}")
    print(f"  Termination:        {settings.v2_termination_enabled}")
    print(f"  Interviewer model:  {settings.profile.interviewer_model}")
    print(f"  Classifier model:   {settings.profile.classifier_model}")
    print(f"  Embedding model:    {settings.profile.embedding_model}")
    print(f"  LLM timeout:        {settings.llm_timeout_s}s")
    print("=" * 70)

    provider = OpenAIProvider()
    Base.metadata.create_all(bind=engine)

    with SessionLocal() as db:
        user_id = "diag-latency-user-001"
        user = db.query(User).filter_by(id=user_id).first()
        if not user:
            user = User(id=user_id, email="diag_latency@aic.local")
            db.add(user)
            db.commit()

        question_service.load_seed_bank(db)

        # ── Bootstrap ──────────────────────────────────────────────────────
        _reset_turn_log()
        _reset_node_log()
        t0 = time.perf_counter()
        session = await create_session(
            db, provider,
            user_id=user_id,
            role="pm",
            mode="standard",
            target_turns=max(5, max_turns),  # minimum 5 per PRD
        )
        session_id = session.id
        bootstrap_ms = int((time.perf_counter() - t0) * 1000)

        print(f"\n[BOOTSTRAP] session_id={session_id}  latency={bootstrap_ms}ms")
        boot_chat = [c for c in _TURN_CALL_LOG if c["kind"] == "chat"]
        boot_embed = [c for c in _TURN_CALL_LOG if c["kind"] == "embed"]
        print(f"  LLM chat calls: {len(boot_chat)}")
        for c in boot_chat:
            print(f"    {c['prompt_name']:30s}  {c['model']:20s}  {c['latency_ms']}ms  repaired={c['repaired']}")
        print(f"  Embed calls:    {len(boot_embed)}")
        for c in boot_embed:
            print(f"    {c['model']:30s}  n_texts={c['num_texts']}  {c['latency_ms']}ms")

        db.refresh(session)
        turn_0 = db.query(SessionTurn).filter_by(session_id=session_id, index=0).first()
        assert turn_0 and turn_0.question_text, "Bootstrap must produce a question"
        print(f"  Opening Q: {turn_0.question_text[:80]}...")

        controller = LangGraphTurnController(db=db, provider=provider)
        all_turn_results = []

        for turn_idx in range(max_turns):
            db.refresh(session)
            pending = None
            for t in session.turns:
                if t.answer_text is None:
                    pending = t
                    break

            if pending is None:
                print(f"\n[TURN {turn_idx+1}] No pending turn — session complete")
                break

            answer = SAMPLE_ANSWERS[turn_idx % len(SAMPLE_ANSWERS)]
            print(f"\n[TURN {turn_idx+1}] Turn index={pending.index}")
            print(f"  Q: {pending.question_text[:80]}...")
            print(f"  A: {answer[:80]}...")

            _reset_turn_log()
            _reset_node_log()

            t_turn = time.perf_counter()
            output = await controller.orchestrate_turn(
                user_id=user_id,
                session_id=session_id,
                answer_text=answer,
                client_turn_id=f"diag-turn-{turn_idx}",
                modality="text",
            )
            turn_ms = int((time.perf_counter() - t_turn) * 1000)

            turn_calls = list(_TURN_CALL_LOG)
            turn_nodes = list(_TURN_NODE_LOG)

            _print_turn_report(turn_idx + 1, turn_ms, turn_calls, turn_nodes)

            all_turn_results.append({
                "turn_idx": turn_idx + 1,
                "wall_ms": turn_ms,
                "chat_calls": len([c for c in turn_calls if c["kind"] == "chat"]),
                "embed_calls": len([c for c in turn_calls if c["kind"] == "embed"]),
                "total_prompt_tokens": sum(c["prompt_tokens"] or 0 for c in turn_calls if c["kind"] == "chat"),
                "total_completion_tokens": sum(c["completion_tokens"] or 0 for c in turn_calls if c["kind"] == "chat"),
                "total_cost_usd": sum(c["cost_usd"] for c in turn_calls if c["kind"] == "chat"),
                "repairs": sum(1 for c in turn_calls if c.get("repaired")),
                "regenerations": sum(1 for n in turn_nodes if n["node"] == "increment_attempt"),
                "fallbacks": sum(1 for n in turn_nodes if n["node"] == "fallback_question"),
                "finished": output.is_finished,
            })

            if output.is_finished:
                print(f"\n  [FINISHED] reason={output.termination_reason}")
                break

        # ── Final cross-turn summary ───────────────────────────────────────────
        print("\n" + "=" * 70)
        print("DIAGNOSTIC SUMMARY — ALL TURNS")
        print("=" * 70)
        print(f"\n{'Turn':>6}  {'Wall':>8}  {'Chat#':>6}  {'Emb#':>5}  {'InTok':>7}  {'OutTok':>7}  {'Cost':>9}  {'Repair':>7}  {'Regen':>6}  {'Fallbk':>7}")
        print("-" * 95)
        for r in all_turn_results:
            print(
                f"  {r['turn_idx']:4d}  {r['wall_ms']:8d}  {r['chat_calls']:6d}  {r['embed_calls']:5d}  "
                f"{r['total_prompt_tokens']:7d}  {r['total_completion_tokens']:7d}  "
                f"${r['total_cost_usd']:8.5f}  {r['repairs']:7d}  {r['regenerations']:6d}  {r['fallbacks']:7d}"
            )
        print("-" * 95)

        if all_turn_results:
            avg_wall = sum(r["wall_ms"] for r in all_turn_results) // len(all_turn_results)
            total_chat = sum(r["chat_calls"] for r in all_turn_results)
            total_emb = sum(r["embed_calls"] for r in all_turn_results)
            total_repairs = sum(r["repairs"] for r in all_turn_results)
            total_regens = sum(r["regenerations"] for r in all_turn_results)
            total_fallbacks = sum(r["fallbacks"] for r in all_turn_results)
            n = len(all_turn_results)
            print(f"\n  Turns diagnosed:        {n}")
            print(f"  Avg wall latency:       {avg_wall}ms / turn")
            print(f"  Total LLM chat calls:   {total_chat} ({total_chat/n:.1f}/turn avg)")
            print(f"  Total embed calls:      {total_emb} ({total_emb/n:.1f}/turn avg)")
            print(f"  Total schema repairs:   {total_repairs}")
            print(f"  Total critic regens:    {total_regens}")
            print(f"  Total fallbacks:        {total_fallbacks}")

        # ── Per-prompt-name histogram ──────────────────────────────────────────
        print("\n\n  [CALL HISTOGRAM by prompt_name — all turns combined]")
        hist: dict[str, list[int]] = defaultdict(list)
        for c in _CALL_LOG:
            hist[f"{c['kind']}:{c['prompt_name']}"].append(c["latency_ms"])
        for key, lats in sorted(hist.items(), key=lambda x: -sum(x[1])):
            avg = sum(lats) // max(len(lats), 1)
            total = sum(lats)
            print(f"    {key:48s}  n={len(lats):3d}  avg={avg:6d}ms  total={total:7d}ms")

        print("\n[DONE] Diagnostic complete.\n")


def main():
    parser = argparse.ArgumentParser(description="Phase 6.1 LangGraph Latency Diagnostic")
    parser.add_argument("--turns", type=int, default=3,
                        help="Number of turns to diagnose (default: 3)")
    args = parser.parse_args()
    asyncio.run(run_diagnostic(max_turns=args.turns))


if __name__ == "__main__":
    main()
