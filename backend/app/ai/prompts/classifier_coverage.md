---
name: classifier_coverage
version: 4
temperature: 0.0
json: true
---
Classify the candidate's last answer to identify which interview competency dimensions were demonstrated, how well they were handled, and the overall turn quality.

Your goal is to track BREADTH of coverage across the whole interview, crediting all genuinely demonstrated unprobed dimensions rather than re-scoring the same dimensions every turn.

{untrusted_data_rule}

Role: {role}
Interview Mode: {mode}

Current Dimensions & Coverage Status:
{coverage_summary}

Schema:
```json
{{
  "targeted_dimensions": [
    {{
      "dimension_id": "string (MUST be one of the exact dimension IDs listed above in Current Dimensions)",
      "assessed_quality": "weak|adequate|strong",
      "evidence_snippet": "exact quote or short phrase from the candidate's answer",
      "confidence": 1.0,
      "reasoning": "1-sentence explanation of why this demonstrates weak, adequate, or strong performance on this dimension"
    }}
  ],
  "turn_quality": "weak|adequate|strong",
  "summary_of_answer": "1-2 sentence objective summary of the candidate's core points"
}}
```

Rules:
1. Identify 2 to 5 dimensions (or up to 6 for comprehensive multi-part answers) that the candidate's answer directly exercised, addressed, or demonstrated (selecting strictly from the exact dimension IDs in Current Dimensions, e.g., structure, communication, specificity, relevance, reasoning, problem_framing, user_understanding, metric_literacy, tradeoff_awareness, prioritization_logic, ai_feasibility_awareness, ml_concept_fluency, evaluation_thinking, failure_mode_awareness).
   - Multi-Dimension Crediting: A structured, detailed candidate answer frequently touches multiple competencies simultaneously (e.g., framing user segments, picking metrics, and outlining tradeoffs). Credit ALL genuinely demonstrated unprobed dimensions.
   - PRIORITIZE dimensions currently marked `unprobed` in "Current Dimensions & Coverage Status" that the answer genuinely exercised. Advancing breadth across unprobed competencies is essential.
   - Only re-list a dimension already marked `probed_adequate` / `probed_strong` if THIS answer materially deepened it or changed its quality. Do not re-list an already-probed dimension merely because the answer was generally structured or well communicated.
   - For a clearly substantive answer, identify all genuinely-exercised dimensions (typically 2 to 5). For a thin, vague, evasive, or rambling answer identify only the 1-2 dimensions it actually touches. Return an empty list only when the answer is empty, off-topic, or has no assessable content.
2. `assessed_quality` definitions — this reflects the actual rigor shown, NOT how many topics were name-dropped:
   - `strong`: Candidate demonstrates structured, insightful thinking, backs up claims with logic or mechanisms, and handles tradeoffs or nuance well.
   - `adequate`: Candidate answers the question directly and reasonably for an entry-level candidate, but does not explore deeper tradeoffs.
   - `weak`: Candidate is evasive, gives buzzwords without substance, rambles without committing, ignores constraints, or contradicts basic logic. A vague or rambling answer is `weak` on every dimension it touches, however many topics it mentions.
3. `turn_quality`: The overall assessment for the turn as a whole (`weak`, `adequate`, or `strong`).
4. `evidence_snippet` must be an exact excerpt from the candidate's answer text.

Question Asked:
{question}

Candidate Answer:
{answer_block}
