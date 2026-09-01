import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError, model_validator

from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, instrumented_call
from app.ai.sanitize import UNTRUSTED_DATA_RULE, wrap_untrusted
from app.schemas.transcript import PublicTranscript, TranscriptTurn

logger = logging.getLogger(__name__)


class EvaluatorScoreOutput(BaseModel):
    dimension: str
    score: int | None
    abstained: bool
    rationale: str

    @model_validator(mode="after")
    def validate_score_xor_abstained(self) -> "EvaluatorScoreOutput":
        if self.abstained and self.score is not None:
            self.abstained = False
        if not self.abstained and self.score is None:
            self.abstained = True
        return self


class EvaluatorEvidenceItem(BaseModel):
    quote: str
    turn_id: str


class EvaluatorEvidenceOutput(BaseModel):
    evidence: list[EvaluatorEvidenceItem]


class BatchedDimensionEvaluation(BaseModel):
    dimension: str
    score: int | None = None
    abstained: bool = False
    rationale: str = ""
    evidence: list[EvaluatorEvidenceItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_score_xor_abstained(self) -> "BatchedDimensionEvaluation":
        if self.abstained and self.score is not None:
            self.abstained = False
        if not self.abstained and self.score is None:
            self.abstained = True
        return self


class BatchedEvaluationOutput(BaseModel):
    evaluations: list[BatchedDimensionEvaluation]


class ContradictionCheckOutput(BaseModel):
    supported: bool
    reason: str
    quote: str = ""


class Evaluator:
    def __init__(self, provider: LLMProvider, seed: int | None = None):
        """``seed`` is None in production (interviewer variety is fine for evaluation calls at
        temperature 0.1) and pinned by the consistency harness so repeated runs of the same
        transcript are comparable (.agents/rules/ai-prompt-rules.md s7, design.md s8.4).
        """
        self.provider = provider
        self.seed = seed

    async def evaluate_star_completeness(self, transcript: PublicTranscript) -> str:
        transcript_text = self._format_transcript(transcript)
        star_prompt_tmpl = load_prompt("evaluator_star")
        prompt = star_prompt_tmpl.render(
            untrusted_data_rule=UNTRUSTED_DATA_RULE, transcript=transcript_text
        )
        msg = Message(role="user", content=prompt)
        res = await instrumented_call(
            self.provider,
            "evaluator_star",
            star_prompt_tmpl.version,
            [msg],
            temperature=star_prompt_tmpl.temperature or 0.1,
            seed=self.seed,
        )
        return res.text.strip()

    def _format_transcript(self, transcript: PublicTranscript) -> str:
        lines = []
        for turn in transcript.turns:
            lines.append(f"--- Turn {turn.index} ({turn.turn_type}) [id: {turn.turn_id}] ---")
            lines.append(f"Interviewer: {turn.question}")
            if turn.answer:
                lines.append(f"Candidate: {wrap_untrusted(turn.answer, 'answer')}")
            else:
                lines.append("Candidate: (No answer provided)")
            lines.append("")
        return "\n".join(lines)

    async def evaluate_dimension(
        self,
        transcript: PublicTranscript,
        dimension_name: str,
        rubric_definition: str,
        anchors: dict[int, str],
        extra_context: str = "",
    ) -> tuple[EvaluatorScoreOutput, EvaluatorEvidenceOutput]:
        transcript_text = self._format_transcript(transcript)
        if extra_context:
            transcript_text += f"\n\nAdditional Context:\n{extra_context}"

        # 1. Scoring Call
        score_prompt_tmpl = load_prompt("evaluator_score")
        score_prompt = score_prompt_tmpl.render(
            dimension_name=dimension_name,
            rubric_definition=rubric_definition,
            anchor_1=anchors.get(1, ""),
            anchor_2=anchors.get(2, ""),
            anchor_3=anchors.get(3, ""),
            anchor_4=anchors.get(4, ""),
            anchor_5=anchors.get(5, ""),
            untrusted_data_rule=UNTRUSTED_DATA_RULE,
            transcript=transcript_text,
        )

        score_msg = Message(role="user", content=score_prompt)
        score_res = await instrumented_call(
            self.provider,
            "evaluator_score",
            score_prompt_tmpl.version,
            [score_msg],
            temperature=score_prompt_tmpl.temperature or 0.1,
            json_schema=EvaluatorScoreOutput,
            seed=self.seed,
        )

        try:
            score_out = EvaluatorScoreOutput.model_validate_json(score_res.text)
        except ValidationError:
            score_out = EvaluatorScoreOutput.model_validate(json.loads(score_res.text))

        if score_out.abstained:
            # If abstained, no need for evidence extraction
            return score_out, EvaluatorEvidenceOutput(evidence=[])

        # 2. Evidence Extraction Call
        evidence_prompt_tmpl = load_prompt("evaluator_evidence")
        evidence_prompt = evidence_prompt_tmpl.render(
            dimension_name=dimension_name,
            rationale=score_out.rationale,
            untrusted_data_rule=UNTRUSTED_DATA_RULE,
            transcript=transcript_text,
        )

        evidence_msg = Message(role="user", content=evidence_prompt)
        evidence_res = await instrumented_call(
            self.provider,
            "evaluator_evidence",
            evidence_prompt_tmpl.version,
            [evidence_msg],
            temperature=evidence_prompt_tmpl.temperature or 0.0,
            json_schema=EvaluatorEvidenceOutput,
            seed=self.seed,
        )

        try:
            evidence_out = EvaluatorEvidenceOutput.model_validate_json(evidence_res.text)
        except ValidationError:
            evidence_out = EvaluatorEvidenceOutput.model_validate(json.loads(evidence_res.text))

        return score_out, evidence_out

    async def evaluate_dimensions_batch(
        self,
        transcript: PublicTranscript,
        dimensions: list[dict[str, Any]],
        extra_context: str = "",
    ) -> list[BatchedDimensionEvaluation]:
        """Evaluates multiple rubric dimensions in a single batched structured LLM call (design-v2.md s5.2)."""
        if not dimensions:
            return []

        transcript_text = self._format_transcript(transcript)

        rubric_parts = []
        for d in dimensions:
            dim_name = d.get("name", "")
            definition = d.get("definition", "")
            anchors = d.get("anchors", {})
            part = [
                f"### Dimension: {dim_name}",
                f"Definition: {definition}",
                "Anchors:",
                f"- Score 1: {anchors.get(1, '')}",
                f"- Score 2: {anchors.get(2, '')}",
                f"- Score 3: {anchors.get(3, '')}",
                f"- Score 4: {anchors.get(4, '')}",
                f"- Score 5: {anchors.get(5, '')}",
            ]
            rubric_parts.append("\n".join(part))
        rubric_batch_text = "\n\n".join(rubric_parts)

        prompt_tmpl = load_prompt("evaluator_batched")
        prompt = prompt_tmpl.render(
            untrusted_data_rule=UNTRUSTED_DATA_RULE,
            rubric_batch_text=rubric_batch_text,
            transcript=transcript_text,
            extra_context=f"\n\nAdditional Context:\n{extra_context}" if extra_context else "",
        )

        msg = Message(role="user", content=prompt)
        res = await instrumented_call(
            self.provider,
            "evaluator_batched",
            prompt_tmpl.version,
            [msg],
            temperature=prompt_tmpl.temperature or 0.1,
            json_schema=BatchedEvaluationOutput,
            seed=self.seed,
        )

        try:
            parsed = BatchedEvaluationOutput.model_validate_json(res.text)
            return parsed.evaluations
        except ValidationError:
            try:
                data = json.loads(res.text)
                if isinstance(data, list):
                    return [BatchedDimensionEvaluation.model_validate(x) for x in data]
                elif isinstance(data, dict):
                    if "evaluations" in data:
                        return [
                            BatchedDimensionEvaluation.model_validate(x)
                            for x in data["evaluations"]
                        ]
                    return [BatchedDimensionEvaluation.model_validate(data)]
            except Exception as exc:
                logger.error(
                    "Failed to parse batched evaluation output: %s. Raw: %s",
                    exc,
                    res.text[:300],
                )

        # Fallback to abstained list for each dimension in batch if JSON parsing fails completely
        return [
            BatchedDimensionEvaluation(
                dimension=d.get("name", ""),
                score=None,
                abstained=True,
                rationale="Malformed evaluator output.",
                evidence=[],
            )
            for d in dimensions
        ]

    async def check_contradiction(
        self,
        claim: str,
        metric_name: str,
        metric_delta: str,
        question: str,
        answer: str,
    ) -> ContradictionCheckOutput:
        """design.md s8.1: does the candidate's own answer back up a resume metric claim?

        Never a score penalty either way -- this only ever produces an info-severity
        GuardrailFlag for the caller to raise. Temperature 0 per
        .agents/rules/ai-prompt-rules.md s7.
        """
        prompt_tmpl = load_prompt("evaluator_contradiction")
        prompt = prompt_tmpl.render(
            claim=claim,
            metric_name=metric_name,
            metric_delta=metric_delta,
            question=question,
            answer=wrap_untrusted(answer, "answer"),
            untrusted_data_rule=UNTRUSTED_DATA_RULE,
        )
        msg = Message(role="user", content=prompt)
        res = await instrumented_call(
            self.provider,
            "evaluator_contradiction",
            1,
            [msg],
            temperature=0.0,
            json_schema=ContradictionCheckOutput,
            seed=self.seed,
        )
        try:
            return ContradictionCheckOutput.model_validate_json(res.text)
        except ValidationError:
            return ContradictionCheckOutput.model_validate(json.loads(res.text))


_CLAIM_WORD_RE = re.compile(r"[A-Za-z]{5,}")


def find_discussing_turn(
    claim: str, metric_name: str, transcript: PublicTranscript
) -> TranscriptTurn | None:
    """Heuristic: has the candidate's own answer actually touched this resume claim?

    A claim the transcript never came near has nothing to contradict -- and nothing to check,
    since there is no answer text to compare it against. Matching is keyword overlap (casefolded,
    5+ letter words) between the claim/metric and an answer, not the interviewer's question: the
    thing we are verifying is whether the candidate's own words back up the claim.
    """
    keywords = {w.casefold() for w in _CLAIM_WORD_RE.findall(f"{claim} {metric_name}")}
    if not keywords:
        return None
    for turn in transcript.turns:
        if not turn.answer:
            continue
        answer_words = {w.casefold() for w in _CLAIM_WORD_RE.findall(turn.answer)}
        if keywords & answer_words:
            return turn
    return None


async def run_contradiction_pass(
    evaluator: Evaluator, transcript: PublicTranscript
) -> list[dict[str, Any]]:
    """Checks every resume metric claim the candidate's answers actually touched.

    Returns one dict per unsupported claim, ready to become a GuardrailFlag(type=contradiction,
    severity=info, shown_to_user=True). Never returns a score adjustment -- design.md s8.1 is
    explicit that this is never a score penalty.
    """
    profile = transcript.candidate_profile or {}
    hits: list[dict[str, Any]] = []
    for evidence in profile.get("resume_evidence", []) or []:
        claim = evidence.get("claim", "")
        for metric in evidence.get("metrics", []) or []:
            metric_name = metric.get("name", "")
            metric_delta = metric.get("delta", "")
            turn = find_discussing_turn(claim, metric_name, transcript)
            if turn is None or not turn.answer:
                continue
            result = await evaluator.check_contradiction(
                claim=claim,
                metric_name=metric_name,
                metric_delta=metric_delta,
                question=turn.question,
                answer=turn.answer,
            )
            if not result.supported:
                hits.append(
                    {
                        "turn_id": turn.turn_id,
                        "claim": claim,
                        "metric": f"{metric_name} {metric_delta}".strip(),
                        "reason": result.reason,
                        "quote": result.quote,
                    }
                )
    return hits
