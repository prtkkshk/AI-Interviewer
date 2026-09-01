---
name: pushback_classify
version: 1
temperature: 0.0
json: true
---
Classify the candidate's answer to the product-sense pushback question.

{untrusted_data_rule}

Schema:
```json
{{
  "answer_quality": "strong|adequate|weak|evasive",
  "addressed_the_challenge": true,
  "new_assumptions": ["..."],
  "contradicts_earlier": false
}}
```

Rules for `answer_quality`:
- `strong`: Candidate directly addresses the challenge, provides clear reasoning, and adapts their plan intelligently.
- `adequate`: Candidate addresses the challenge but reasoning is thin or adaptation is basic.
- `weak`: Candidate flounders, gives up, or gives an answer that doesn't make sense.
- `evasive`: Candidate ignores the constraint or challenge entirely, trying to answer a different question.

Example 1:
Input answer: "I would just ignore the constraint and build the feature anyway."
Output: {{"answer_quality": "evasive", "addressed_the_challenge": false, "new_assumptions": [], "contradicts_earlier": false}}

Example 2:
Input answer: "Since we have no eng resources, I'd look into no-code tools to build a prototype first."
Output: {{"answer_quality": "strong", "addressed_the_challenge": true, "new_assumptions": ["No-code tools are available"], "contradicts_earlier": false}}

The question you asked was:
{question}

The candidate answered:
{answer_block}
