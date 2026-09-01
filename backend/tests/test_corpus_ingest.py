"""Unit tests for corpus ingestion helper and anti-verbatim guardrails."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add scripts directory to path for test imports
SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from corpus_ingest import check_anti_verbatim, extract_patterns_from_file

from app.ai.mock import MockProvider
from app.models.enums import ChunkSourceType, ChunkType


def test_anti_verbatim_exact_substring_rejection() -> None:
    source_notes = (
        "In our mock interview on YouTube, the coach specifically said: "
        "'When the candidate forgets to calculate unit economics on high-cost delivery orders, "
        "always challenge them to break down the delivery driver margins.'"
    )

    # Candidate text containing the exact 35+ char sentence
    verbatim_text = "Always challenge them to break down the delivery driver margins."
    is_clean, reason = check_anti_verbatim(source_notes, verbatim_text)
    assert not is_clean
    assert "substring match" in reason.lower() or "similarity" in reason.lower()


def test_anti_verbatim_fuzzy_sentence_rejection() -> None:
    source_notes = "The candidate suggested an A/B test with 50% traffic allocation across all major metropolitan markets."
    close_paraphrase = "The candidate suggested an A/B test with 50% traffic allocation across major metro markets."

    is_clean, reason = check_anti_verbatim(source_notes, close_paraphrase)
    assert not is_clean
    assert "similarity" in reason.lower() or "verbatim" in reason.lower()


def test_anti_verbatim_clean_generalized_pattern_acceptance() -> None:
    source_notes = (
        "In video 14, John asked Alice about building a pet food marketplace. "
        "Alice talked about adding video reviews, but John asked her if pet owners actually watch videos."
    )

    generalized_technique = (
        "When a candidate proposes rich multi-media features for a transactional utility product, "
        "prompt them to validate whether the target user persona has the intent and context to consume that format."
    )

    is_clean, reason = check_anti_verbatim(source_notes, generalized_technique)
    assert is_clean
    assert "Passed" in reason


@pytest.mark.asyncio
async def test_extract_patterns_from_file(tmp_path: Path) -> None:
    # Create sample local notes file
    sample_file = tmp_path / "mock_interview_notes.txt"
    sample_file.write_text(
        "Observation from Senior PM interview session:\n"
        "The interviewer repeatedly stopped the candidate whenever they made assumptions about rider willingness to pay.\n"
        "They insisted on seeing a sensitivity analysis across pricing tiers before discussing UI wireframes.",
        encoding="utf-8",
    )

    # Mock response returning one clean chunk and one verbatim chunk
    mock_json = (
        '{"extracted_chunks": ['
        '{"id": "im_willingness_to_pay_probe", "title": "Willingness-to-Pay Sensitivity Probe", '
        '"type": "interviewer_move", "role": "pm", "competency_tags": ["monetization", "tradeoffs"], '
        '"difficulty": "fresher", '
        '"text": "When a candidate sets pricing without empirical elasticity data, request a sensitivity analysis across customer willingness tiers before UI design.", '
        '"source_note": "Extracted pattern on pricing assumptions"},'
        '{"id": "im_verbatim_failing_chunk", "title": "Verbatim Quote Chunk", '
        '"type": "interviewer_move", "role": "pm", "competency_tags": ["tradeoffs"], '
        '"difficulty": "fresher", '
        '"text": "The interviewer repeatedly stopped the candidate whenever they made assumptions about rider willingness to pay.", '
        '"source_note": "Should fail anti-verbatim check"}'
        "]}"
    )

    mock_provider = MockProvider(responses=[mock_json])

    extracted = await extract_patterns_from_file(
        sample_file, ChunkType.INTERVIEWER_MOVE, mock_provider
    )

    # Verbatim chunk must be filtered out, clean chunk preserved
    assert len(extracted) == 1
    chunk = extracted[0]
    assert chunk.id == "im_willingness_to_pay_probe"
    assert chunk.active is False  # Never auto-activated
    assert chunk.source_type == ChunkSourceType.REAL_CONTENT_PATTERN
    assert "willingness tiers" in chunk.text
