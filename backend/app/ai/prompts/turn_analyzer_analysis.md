---
name: turn_analyzer_analysis
version: 3
temperature: 0.0
max_tokens: 800
json: true
---
Analyze the candidate's answer concisely. Extract competency signals, quality, and key observations using minimal tokens.

{untrusted_data_rule}

Role: {role}
Interview Mode: {mode}

Current Coverage Dimensions:
{coverage_summary}

Prior Turns (recent context):
{prior_turns_context}

You MUST output a single JSON object matching this exact schema:

{{{{"coverage_classifications": [{{{{"dimension_id": "string", "assessed_quality": "weak|adequate|strong|unprobed", "evidence_snippet": "short quote <= 15 words", "confidence": 1.0, "reasoning": "concise phrase <= 10 words"}}}}], "overall_turn_quality": "strong|adequate|weak|off_topic|empty|insufficient|contradictory", "strength_signals": [{{{{"signal_type": "short_label", "dimension_id": "dim or null", "evidence_snippet": "short quote <= 15 words", "confidence": 1.0}}}}], "weakness_signals": [{{{{"signal_type": "short_label", "dimension_id": "dim or null", "evidence_snippet": "short quote <= 15 words", "confidence": 1.0}}}}], "uncertainty_signals": [{{{{"dimension_id": "dim", "reason": "concise phrase <= 10 words", "confidence": 0.5}}}}], "contradiction_flags": [{{{{"claim": "concise phrase <= 10 words", "contradicted_by": "concise phrase <= 10 words", "dimension_id": "dim or null", "severity": "info|warning|critical"}}}}], "emergent_targets": [{{{{"dimension_id": "dim", "reason": "concise phrase <= 10 words", "suggested_priority": 5.0}}}}], "mode_specific_signals": {{}}, "difficulty_snapshot": {{}}}}}}

Rules:
1. Identify 1 to 3 dimensions most directly demonstrated (prioritize unprobed dimensions from Current Coverage Dimensions). Maximum 3 items in coverage_classifications.
2. Quality definitions:
   - strong: Structured, insightful thinking with logic, mechanisms, or tradeoffs.
   - adequate: Direct, reasonable answer for an entry-level candidate without deeper exploration.
   - weak: Evasive, buzzwords without substance, ignores constraints, contradicts logic.
   - off_topic: Answer does not address the question asked.
   - empty: No substantive content provided.
   - insufficient: Too brief to evaluate meaningfully.
   - contradictory: Answer contains internal contradictions.
3. Keep ALL snippets and reasons extremely concise:
   - evidence_snippet: exact excerpt from candidate answer, max 15 words.
   - reasoning: max 10 words.
   - reasons, claims, signal types: short labels/phrases, max 10 words.
4. Bound list sizes strictly:
   - coverage_classifications: 1-3 items.
   - strength_signals: max 2 items (empty array [] if none).
   - weakness_signals: max 2 items (empty array [] if none).
   - uncertainty_signals: max 1 item (empty array [] if none).
   - contradiction_flags: max 1 item (empty array [] if none).
   - emergent_targets: max 2 items (empty array [] if none).
5. overall_turn_quality is the holistic assessment of the entire turn.
6. For contradictions: flag only genuine contradictions within this answer or against prior context.
7. For emergent targets: only suggest dimensions that genuinely emerged from the answer.
8. For mode_specific_signals: in product_sense include pushback relevance; in metrics include investigation signals; in behavioral include STAR completeness signals. Empty dict {{}} if not applicable.
9. For difficulty_snapshot: report perceived difficulty signals as float values 0.0-1.0. Empty dict {{}} if not assessable.

Question Asked:
{question}

Candidate Answer:
{answer_block}
