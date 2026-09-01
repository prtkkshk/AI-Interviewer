import logging
import re

from rapidfuzz import fuzz

from app.schemas.evaluation import DimensionScore, EvidenceItem
from app.schemas.transcript import PublicTranscript

logger = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    """Normalize text: casefold, collapse whitespace, strip smart quotes/punctuation."""
    if not text:
        return ""
    text = text.casefold()
    text = text.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def verify_evidence(
    quote: str, expected_turn_id: str | None, transcript: PublicTranscript
) -> EvidenceItem | None:
    """
    Verifies a quote against the transcript.
    Returns EvidenceItem(verified=True, ...) if matched, or None if it should be dropped.
    """
    norm_quote = normalize_text(quote)
    if not norm_quote:
        return None

    # Find the specific turn
    target_turn = next((t for t in transcript.turns if t.turn_id == expected_turn_id), None)

    # 1. Exact substring on expected turn
    if target_turn and target_turn.answer:
        norm_answer = normalize_text(target_turn.answer)
        if norm_quote in norm_answer:
            return EvidenceItem(
                quote=quote, turn_id=expected_turn_id, verified=True, match_ratio=1.0
            )

    # 2. Fuzzy match on expected turn
    if target_turn and target_turn.answer:
        norm_answer = normalize_text(target_turn.answer)
        ratio = fuzz.partial_ratio(norm_quote, norm_answer)
        if ratio >= 90:
            return EvidenceItem(
                quote=quote, turn_id=expected_turn_id, verified=True, match_ratio=ratio / 100.0
            )

    # 3. Fuzzy match across all answers
    best_ratio = 0.0
    best_turn_id = None

    for turn in transcript.turns:
        if not turn.answer:
            continue
        norm_answer = normalize_text(turn.answer)

        # Check exact first
        if norm_quote in norm_answer:
            return EvidenceItem(quote=quote, turn_id=turn.turn_id, verified=True, match_ratio=1.0)

        ratio = fuzz.partial_ratio(norm_quote, norm_answer)
        if ratio > best_ratio:
            best_ratio = ratio
            best_turn_id = turn.turn_id

    if best_ratio >= 90:
        return EvidenceItem(
            quote=quote, turn_id=best_turn_id, verified=True, match_ratio=best_ratio / 100.0
        )

    # 4. Drop the quote (unverified)
    logger.warning("Unverified quote dropped: %r for expected turn %r", quote, expected_turn_id)
    return None


def process_dimension_evidence(
    dimension: DimensionScore, transcript: PublicTranscript, extracted_quotes: list[dict]
) -> tuple[DimensionScore, bool]:
    """
    Verifies quotes for a dimension, updating the dimension in-place.
    Returns the updated dimension and a boolean indicating if ANY unverified evidence was dropped.
    """
    if dimension.abstained:
        return dimension, False

    verified_evidence = []
    dropped_any = False

    for item in extracted_quotes:
        verified_item = verify_evidence(item.get("quote", ""), item.get("turn_id"), transcript)
        if verified_item:
            verified_evidence.append(verified_item)
        else:
            dropped_any = True

    dimension.evidence = verified_evidence

    if dropped_any:
        # Downgrade confidence
        if dimension.confidence == "high":
            dimension.confidence = "medium"
        elif dimension.confidence == "medium":
            dimension.confidence = "low"

    if not verified_evidence:
        # If no verified evidence remains, dimension abstains
        dimension.abstained = True
        dimension.score = None
        dimension.confidence = "low"
        dimension.rationale += (
            " [Abstained: No verified evidence found to support the initial score.]"
        )

    return dimension, dropped_any
