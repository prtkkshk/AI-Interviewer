---
name: evaluator_evidence
version: 2
temperature: 0.0
json: true
---
You are an expert evaluator. You have just assessed an interview transcript for the dimension **{dimension_name}** and given this rationale:
"{rationale}"

Your job is to extract exact, verbatim quotes from the candidate's answers in the transcript that support this rationale.

Rules:
- Extract 1 to 3 quotes.
- The quotes MUST be exact substrings copied character-for-character from the candidate's own
  answer text inside the <untrusted_data> blocks in the transcript below. Never paraphrase,
  summarize, or invent a quote.
- Never copy wording from these instructions or from the example below into your answer --
  that example's exact wording will never appear in a real transcript, so if it ever matches
  what you output, you have made a mistake. Only text that actually appears in the transcript
  below is a valid quote.
- Do not extract quotes from the interviewer's questions.
- If no quote strongly supports the rationale, return an empty list.

Output exactly this JSON schema:
```json
{{
  "evidence": [
    {{
      "quote": "string (the exact verbatim quote)",
      "turn_id": "string (the turn_id of the transcript turn containing this quote)"
    }}
  ]
}}
```

Example of the SHAPE only -- placeholder text, not a real transcript quote:
Output: {{"evidence": [{{"quote": "xq7 placeholder wording xq7, never copy this", "turn_id": "turn-999"}}]}}
Output: {{"evidence": []}}

{untrusted_data_rule}

Here is the observable public transcript of the interview session:
{transcript}

Extract evidence for the rationale on {dimension_name}.
