"""corpus_ingest.py — Ephemeral-input pattern extraction helper for AI Interview Coach v2.

Operationalizes design-v2.md §4.4 #2:
- Takes a local file path (e.g. scratch/mock_notes.txt) provided by the owner.
- Uses OpenAI/LLM to extract original, generalized interview technique/pattern descriptions.
- Programmatically verifies that output does NOT contain verbatim quotes or close paraphrases.
- Writes draft YAML chunks to backend/app/content/corpus/drafts/ with active: false.
- Never downloads or fetches from URLs.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

# Ensure backend app is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ai.mock import MockProvider
from app.ai.openai_provider import OpenAIProvider
from app.ai.provider import LLMProvider, Message
from app.models.enums import ChunkRole, ChunkSourceType, ChunkType
from app.schemas.corpus import CorpusChunkSchema

DRAFTS_DIR = BACKEND_DIR / "app" / "content" / "corpus" / "drafts"


class ExtractedChunkDraft(BaseModel):
    id: str = Field(description="Unique snake_case identifier e.g. im_probing_tradeoff_01")
    title: str = Field(description="Short human readable title")
    type: ChunkType
    role: ChunkRole = ChunkRole.BOTH
    competency_tags: list[str] = Field(description="1-4 competency tags e.g. ['product_sense', 'tradeoffs']")
    difficulty: str = "fresher"
    text: str = Field(description="Original, generalized technique or pattern description (NOT quoting or paraphrasing the source text)")
    source_note: str = Field(description="Brief note on what general pattern was extracted")


class IngestionBatchOutput(BaseModel):
    extracted_chunks: list[ExtractedChunkDraft] = Field(default_factory=list)


EXTRACTION_SYSTEM_PROMPT = """You are an expert interview coach extracting generalized interview patterns and techniques.
Your job is to read user-supplied interview notes or transcripts and extract high-level, original, generalized techniques.

CRITICAL ANTI-VERBATIM RULES:
1. Do NOT quote the input text.
2. Do NOT closely paraphrase sentences from the input text.
3. Express the underlying methodology, questioning tactic, or framework in your own clean, generalized coaching terminology.
4. If you cannot describe a pattern without echoing the source's exact wording, skip it.
5. All extracted chunks must be generalized for any PM / AI PM interview, not tied to specific private anecdotes or company brand specifics.
"""


def check_anti_verbatim(source_text: str, candidate_text: str) -> tuple[bool, str]:
    """Check that candidate text contains zero near-exact quotes or close paraphrases of the source.

    Returns (is_clean, reason).
    """
    clean_src = re.sub(r"\s+", " ", source_text.strip().lower())
    clean_cand = re.sub(r"\s+", " ", candidate_text.strip().lower())

    # 1. Exact substring check for any phrase >= 35 chars
    window_size = 35
    for i in range(len(clean_cand) - window_size + 1):
        sub = clean_cand[i : i + window_size]
        if sub in clean_src:
            return False, f"Verbatim substring match found: {sub!r}"

    # 2. Fuzzy sentence match check
    sentences = re.split(r"[.!?\n]+", candidate_text)
    for sent in sentences:
        s_clean = sent.strip().lower()
        if len(s_clean) < 25:
            continue
        ratio = fuzz.partial_ratio(s_clean, clean_src)
        if ratio > 85:
            return False, f"High similarity ({ratio}%) with source sentence: {sent!r}"

    return True, "Passed anti-verbatim verification"


async def extract_patterns_from_file(
    file_path: Path,
    chunk_type_hint: ChunkType | None,
    provider: LLMProvider,
) -> list[CorpusChunkSchema]:
    """Read local file, call LLM to extract draft chunks, and verify anti-verbatim rules."""
    if not file_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {file_path}")

    source_text = file_path.read_text(encoding="utf-8").strip()
    if len(source_text) < 50:
        raise ValueError(f"Input file is too short ({len(source_text)} chars) for meaningful pattern extraction.")

    user_content = (
        f"Extract generalized interview patterns from the following input notes.\n"
        f"Preferred chunk type hint: {chunk_type_hint.value if chunk_type_hint else 'interviewer_move'}\n\n"
        f"<input_notes>\n{source_text}\n</input_notes>"
    )

    messages = [
        Message(role="system", content=EXTRACTION_SYSTEM_PROMPT),
        Message(role="user", content=user_content),
    ]

    response = await provider.chat(
        messages=messages,
        temperature=0.2,
        json_schema=IngestionBatchOutput,
    )

    parsed = IngestionBatchOutput.model_validate_json(response.text)
    verified_chunks: list[CorpusChunkSchema] = []

    for draft in parsed.extracted_chunks:
        is_clean, reason = check_anti_verbatim(source_text, draft.text)
        if not is_clean:
            print(f"[-] Rejected draft '{draft.id}': {reason}")
            continue

        chunk_schema = CorpusChunkSchema(
            id=draft.id,
            title=draft.title,
            type=draft.type,
            role=draft.role,
            competency_tags=draft.competency_tags,
            difficulty=draft.difficulty,
            text=draft.text,
            source_type=ChunkSourceType.REAL_CONTENT_PATTERN,
            source_note=f"Extracted pattern via corpus_ingest: {draft.source_note}",
            active=False,  # Drafts are NEVER auto-activated
            metadata={"source_file": file_path.name, "anti_verbatim_check": "passed"},
        )
        verified_chunks.append(chunk_schema)

    return verified_chunks


def save_draft_chunks(chunks: list[CorpusChunkSchema], out_file: Path) -> None:
    """Save verified draft chunks to YAML file."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    chunk_dicts = [c.model_dump(mode="json") for c in chunks]
    with open(out_file, "w", encoding="utf-8") as f:
        yaml.dump(chunk_dicts, f, sort_keys=False, allow_unicode=True)
    print(f"[+] Saved {len(chunks)} draft chunks to {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract generalized interview patterns from local file into draft corpus chunks.")
    parser.add_argument("--file", required=True, type=Path, help="Path to local text or transcript file (e.g. scratch/notes.txt)")
    parser.add_argument("--type", choices=[t.value for t in ChunkType], default="interviewer_move", help="Target chunk type")
    parser.add_argument("--output", type=Path, default=None, help="Output YAML file path (default in content/corpus/drafts/)")
    parser.add_argument("--mock", action="store_true", help="Use mock provider for testing")

    args = parser.parse_args()

    chunk_type = ChunkType(args.type)
    provider: LLMProvider
    if args.mock:
        # Return mock JSON response
        mock_json = (
            '{"extracted_chunks": [{"id": "im_tradeoff_probing_sample", "title": "Tradeoff Probing Move", '
            '"type": "interviewer_move", "role": "both", "competency_tags": ["tradeoffs", "product_sense"], '
            '"difficulty": "fresher", "text": "When a candidate suggests a solution, ask them to contrast it with the opposite strategy.", '
            '"source_note": "Extracted pattern of comparative questioning"}]}'
        )
        provider = MockProvider(responses=[mock_json])
    else:
        provider = OpenAIProvider()

    out_file = args.output or (DRAFTS_DIR / f"draft_{args.file.stem}.yaml")

    chunks = asyncio.run(extract_patterns_from_file(args.file, chunk_type, provider))
    if chunks:
        save_draft_chunks(chunks, out_file)
    else:
        print("No verified chunks extracted from source file.")


if __name__ == "__main__":
    main()
