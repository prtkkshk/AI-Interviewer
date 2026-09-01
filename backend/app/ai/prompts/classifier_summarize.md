---
name: classifier_summarize
version: 1
temperature: 0.0
json: true
---
You are maintaining a rolling summary of an ongoing mock interview session.

{untrusted_data_rule}

Role: {role}
Interview Mode: {mode}

Existing Summary:
{existing_summary}

New Turns to Fold In:
{new_turns_block}

Schema:
```json
{{
  "summary": "2-4 sentence dense running summary capturing key user stances, specific product decisions, core strengths/weaknesses shown, and major unresolved threads"
}}
```

Guidelines:
- Keep the summary factual, objective, and dense.
- Mention specific user segments, proposed solutions, or metrics the candidate chose.
- Highlight any persistent weaknesses or demonstrated strengths.
- Output MUST be 2 to 4 sentences total.
