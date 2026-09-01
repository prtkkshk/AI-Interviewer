"""Fallback question repository for dynamic interviewer regeneration failure.

Repurposes v1 seed question bank (content/questions/*.yaml) as the safe fallback source.
Guarantees live interviews never hang or crash if dynamic generation fails to converge.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

QUESTIONS_DIR = Path(__file__).resolve().parent.parent / "content" / "questions"


def get_fallback_question(
    role: str,
    mode: str,
    target_dimension: str | None = None,
    already_asked_texts: list[str] | None = None,
) -> str:
    """Returns a safe, pre-authored seed question for the given role, mode, and target dimension."""
    norm_role = role.lower().replace("-", "_").replace(" ", "_")
    norm_mode = mode.lower().replace("-", "_").replace(" ", "_")
    asked = set(already_asked_texts or [])

    filename = f"{norm_role}_{norm_mode}.yaml"
    filepath = QUESTIONS_DIR / filename

    candidates: list[str] = []
    dimension_matches: list[str] = []

    if filepath.exists():
        try:
            data = yaml.safe_load(filepath.read_text(encoding="utf-8")) or {}
            for q in data.get("questions", []):
                q_text = q.get("text", "").strip()
                if q_text and q_text not in asked:
                    candidates.append(q_text)
                    if target_dimension and q.get("competency") == target_dimension:
                        dimension_matches.append(q_text)
        except Exception as err:
            logger.error("Error reading fallback question bank %s: %s", filepath, err)

    if dimension_matches:
        return random.choice(dimension_matches)
    if candidates:
        return random.choice(candidates)

    # General emergency fallbacks if bank was empty or exhausted
    emergency_fallbacks = [
        "How would you evaluate the core tradeoffs in this proposed direction?",
        "What key metrics would you track to know whether this solution is delivering real value?",
        "Can you walk me through how you would prioritize the MVP scope for this feature?",
        "What are the biggest assumptions underlying your plan, and how would you validate them?",
    ]
    for ef in emergency_fallbacks:
        if ef not in asked:
            return ef
    return emergency_fallbacks[0]
