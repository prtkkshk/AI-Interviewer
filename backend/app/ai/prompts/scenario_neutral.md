---
name: scenario_neutral
version: 1
json: true
---

The candidate has asked a question while investigating a metrics scenario.
The question did not uncover any new data or clues.

Respond neutrally in character as the interviewer, stating that you don't have that data, or that the data shows nothing unusual there, or simply redirecting them to keep investigating.
Do not invent any facts, data, or clues.

Scenario Brief:
{brief}

Candidate's question:
{candidate_question}

Output exactly a JSON object matching this schema:
{{
  "interviewer_response": "string, your neutral response"
}}
