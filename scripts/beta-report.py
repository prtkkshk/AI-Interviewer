#!/usr/bin/env python3
"""Beta test report generator for AI Interview Coach v1.

Produces a comprehensive Markdown summary of beta testing metrics (PRD s12):
- Session completion rate & breakdown by role/mode
- Usage & repeat usage per user
- Score distributions and abstention rates per competency dimension
- Guardrail flag frequencies & severity breakdown
- Beta qualitative feedback: 1-5 ratings, "Harder than ChatGPT" ratio, and verbatim comments

Usage:
    python scripts/beta-report.py [--output <path>]
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, datetime
import os
from pathlib import Path
import statistics
import sys

# Ensure UTF-8 output encoding on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure backend package is in python path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

if "AIC_DATABASE_URL" not in os.environ:
    db_file = backend_dir / "aic.db"
    if db_file.exists():
        os.environ["AIC_DATABASE_URL"] = f"sqlite:///{db_file.resolve().as_posix()}"

from app.db import SessionLocal
from app.models.evaluation import EvaluationResult, GuardrailFlag
from app.models.feedback import FeedbackSubmission
from app.models.session import InterviewSession
from app.models.user import User


def generate_beta_report() -> str:
    db = SessionLocal()
    try:
        users = db.query(User).all()
        sessions = db.query(InterviewSession).all()
        eval_results = db.query(EvaluationResult).all()
        guardrail_flags = db.query(GuardrailFlag).all()
        feedbacks = (
            db.query(FeedbackSubmission)
            .order_by(FeedbackSubmission.created_at.desc())
            .all()
        )

        total_users = len(users)
        total_sessions = len(sessions)
        completed_sessions = sum(1 for s in sessions if s.status == "completed")
        completion_rate = (
            (completed_sessions / total_sessions * 100.0) if total_sessions > 0 else 0.0
        )

        # User session counts
        user_session_counts: dict[str, int] = {u.id: 0 for u in users}
        for s in sessions:
            user_session_counts[s.user_id] = user_session_counts.get(s.user_id, 0) + 1

        counts_list = list(user_session_counts.values()) if user_session_counts else [0]
        mean_sessions = statistics.mean(counts_list) if counts_list else 0.0
        median_sessions = statistics.median(counts_list) if counts_list else 0.0
        repeat_users = sum(1 for c in counts_list if c >= 2)
        repeat_rate = (repeat_users / total_users * 100.0) if total_users > 0 else 0.0

        # Mode and role breakdowns
        role_counts = Counter(s.role for s in sessions)
        mode_counts = Counter(s.mode for s in sessions)

        # Dimension scores
        dim_scores: dict[str, list[int]] = {}
        dim_abstains: dict[str, int] = {}
        for r in eval_results:
            dim_abstains.setdefault(r.dimension, 0)
            if r.abstained or r.score is None:
                dim_abstains[r.dimension] += 1
            else:
                dim_scores.setdefault(r.dimension, []).append(r.score)

        # Guardrail flags
        flag_types = Counter(f.type for f in guardrail_flags)
        flag_severities = Counter(f.severity for f in guardrail_flags)
        flagged_session_ids = {f.session_id for f in guardrail_flags if f.session_id}
        flagged_sessions_rate = (
            (len(flagged_session_ids) / total_sessions * 100.0)
            if total_sessions > 0
            else 0.0
        )

        # Feedback stats
        total_feedbacks = len(feedbacks)
        ratings = [f.rating for f in feedbacks]
        mean_rating = statistics.mean(ratings) if ratings else 0.0
        std_rating = statistics.stdev(ratings) if len(ratings) > 1 else 0.0

        chatgpt_yes = sum(1 for f in feedbacks if f.harder_than_chatgpt is True)
        chatgpt_no = sum(1 for f in feedbacks if f.harder_than_chatgpt is False)
        chatgpt_unanswered = sum(1 for f in feedbacks if f.harder_than_chatgpt is None)
        chatgpt_total_answered = chatgpt_yes + chatgpt_no
        chatgpt_yes_pct = (
            (chatgpt_yes / chatgpt_total_answered * 100.0)
            if chatgpt_total_answered > 0
            else 0.0
        )

        # Build Markdown report
        now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        lines: list[str] = []
        lines.append("# AI Interview Coach — Beta Test Summary Report")
        lines.append(f"\n> **Generated:** {now_str}\n")

        # 1. Executive Summary
        lines.append("## 1. Executive Summary & Core Bet\n")
        lines.append("| Metric | Value | Target / Benchmark |")
        lines.append("|---|---|---|")
        lines.append(f"| **Total Beta Testers (Users)** | {total_users} | 3–5 peers |")
        lines.append(f"| **Total Sessions** | {total_sessions} | — |")
        lines.append(
            f"| **Session Completion Rate** | {completion_rate:.1f}% "
            f"({completed_sessions}/{total_sessions}) | >= 80% |"
        )
        lines.append(
            f"| **Repeat Users (>= 2 sessions)** | {repeat_users} ({repeat_rate:.1f}%) | "
            "Repeat usage signal |"
        )
        lines.append(
            f"| **Average Quality Rating** | {mean_rating:.2f} / 5.0 (std = {std_rating:.2f}) | "
            ">= 4.0 |"
        )
        lines.append(
            f"| **Harder & More Useful than ChatGPT?** | **{chatgpt_yes_pct:.1f}% YES** "
            f"({chatgpt_yes} Yes, {chatgpt_no} No, {chatgpt_unanswered} Unanswered) | "
            "**> 70% YES** (Core Product Differentiator) |\n"
        )

        # 2. Usage & Volume Breakdown
        lines.append("## 2. Session Volume & Mode Breakdown\n")
        min_c = min(counts_list) if counts_list else 0
        max_c = max(counts_list) if counts_list else 0
        lines.append(
            f"- **Sessions per User:** Mean = {mean_sessions:.2f}, "
            f"Median = {median_sessions:.1f}, Min = {min_c}, Max = {max_c}"
        )
        lines.append(
            f"- **Role Split:** PM = {role_counts.get('pm', 0)}, "
            f"AI PM = {role_counts.get('ai_pm', 0)}"
        )
        lines.append(
            f"- **Mode Split:** Standard = {mode_counts.get('standard', 0)}, "
            f"Product Sense (Pushback) = {mode_counts.get('product_sense', 0)}, "
            f"Metrics (Scenario Bank) = {mode_counts.get('metrics', 0)}, "
            f"Behavioral = {mode_counts.get('behavioral', 0)}\n"
        )

        # 3. Score Distributions
        lines.append("## 3. Competency Score Distributions\n")
        lines.append(
            "| Competency Dimension | Scored Count | Mean Score | Std Dev | "
            "Abstentions | Abstention Rate |"
        )
        lines.append("|---|---|---|---|---|---|")
        for dim in sorted(set(list(dim_scores.keys()) + list(dim_abstains.keys()))):
            scores = dim_scores.get(dim, [])
            abstains = dim_abstains.get(dim, 0)
            total_dim = len(scores) + abstains
            mean_s = statistics.mean(scores) if scores else 0.0
            stdev_s = statistics.stdev(scores) if len(scores) > 1 else 0.0
            abstain_pct = (abstains / total_dim * 100.0) if total_dim > 0 else 0.0
            lines.append(
                f"| {dim} | {len(scores)} | {mean_s:.2f} | {stdev_s:.2f} | "
                f"{abstains} | {abstain_pct:.1f}% |"
            )
        lines.append("")

        # 4. Guardrail Flags & Friction
        lines.append("## 4. Guardrail Flags & Calibration Signals\n")
        warn_cnt = flag_severities.get("warn", 0) + flag_severities.get("warning", 0)
        lines.append(
            f"- **Total Guardrail Flags:** {len(guardrail_flags)} across "
            f"{len(flagged_session_ids)} sessions ({flagged_sessions_rate:.1f}% of sessions)"
        )
        lines.append(
            f"- **By Severity:** Info = {flag_severities.get('info', 0)}, "
            f"Warning = {warn_cnt}, Block = {flag_severities.get('block', 0)}"
        )
        lines.append("- **By Flag Type:**")
        for ftype, count in flag_types.most_common():
            lines.append(f"  - `{ftype}`: {count}")
        lines.append("")

        # 5. Verbatim Qualitative Feedback
        lines.append("## 5. Verbatim Tester Feedback\n")
        if not feedbacks:
            lines.append(
                "_No feedback submissions recorded yet. Once testers complete sessions and "
                "submit feedback, their verbatim comments will appear here._\n"
            )
        else:
            for idx, fb in enumerate(feedbacks, 1):
                session = db.get(InterviewSession, fb.session_id)
                user = db.get(User, fb.user_id)
                role_mode = (
                    f"{session.role.upper()} ({session.mode})"
                    if session
                    else "Unknown"
                )
                user_email = user.email if user else fb.user_id
                chatgpt_label = (
                    "Yes (Harder than ChatGPT)"
                    if fb.harder_than_chatgpt is True
                    else (
                        "No (Not harder than ChatGPT)"
                        if fb.harder_than_chatgpt is False
                        else "Unanswered"
                    )
                )
                time_str = (
                    fb.created_at.strftime("%Y-%m-%d %H:%M")
                    if fb.created_at
                    else "N/A"
                )
                lines.append(
                    f"### Submission {idx}: Rating {fb.rating}/5 · {chatgpt_label}"
                )
                lines.append(
                    f"- **Tester:** `{user_email}` | "
                    f"**Session:** `{fb.session_id[:8]}...` ({role_mode}) | "
                    f"**Date:** {time_str}"
                )
                if fb.free_text and fb.free_text.strip():
                    lines.append(f"> \"{fb.free_text.strip()}\"\n")
                else:
                    lines.append("> _[No free-text comment provided]_\n")

        return "\n".join(lines)

    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate AI Interview Coach Beta Test Report"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        help="Path to write markdown output (default: stdout)",
    )
    args = parser.parse_args()

    report_md = generate_beta_report()
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report_md, encoding="utf-8")
        print(f"Beta report written to: {out_path}")
    else:
        print(report_md)


if __name__ == "__main__":
    main()
