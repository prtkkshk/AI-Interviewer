---
name: scenario_classify
version: 1
json: true
---

The candidate has asked a question while investigating a metrics scenario.
Determine if the candidate's question matches any of the locked clues' intents.

Available locked clues:
<locked_clues>
{locked_clues}
</locked_clues>

Candidate's question:
{candidate_question}

Output exactly a JSON object matching this schema:
{{
  "clue_id": "string ID of the matched clue, or null if none match"
}}

Examples:
- If the candidate asks "What was the breakdown by operating system?" and there's a clue with intent "Candidate asks about platform/device split.", return that clue's ID.
- If the candidate asks "Did we change the color of the button?" and no clue intent matches, return null.
