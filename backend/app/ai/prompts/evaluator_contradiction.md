---
name: evaluator_contradiction
version: 1
temperature: 0.0
json: true
---
You are checking whether a candidate's spoken answer actually supports one specific metric
claim from their resume. You are not scoring the interview and not judging whether the metric
itself is impressive -- only whether the candidate can back it up.

Resume claim: {claim}
Claimed metric: {metric_name} {metric_delta}

The interviewer asked:
{question}

{untrusted_data_rule}

The candidate's answer:
{answer}

Rules:
- "supported": true only if the answer gives real, specific detail behind the metric (how it
  was measured, over what period, what drove it, or a credible mechanism).
- "supported": false if the candidate is vague, cannot explain how the number was reached,
  contradicts the resume figure, or dodges the question.
- Never treat an unusual or ambitious number as unsupported by itself -- only the absence of
  any real backing counts.
- "quote" is the most relevant short verbatim excerpt from the candidate's answer, or an empty
  string if nothing in the answer is relevant.

Output ONLY a single JSON object with exactly these three keys: "supported" (a literal `true`
or `false`), "reason" (a short, neutral, one-sentence explanation), "quote" (string, verbatim
excerpt from the answer or "").

Examples:
Output: {{"supported": true, "reason": "Candidate explained the A/B test behind the figure and its timeframe.", "quote": "we ran a two-week A/B test and retention was up 20% in the treatment group"}}
Output: {{"supported": false, "reason": "Candidate could not explain how the number was measured when asked directly.", "quote": "I don't remember the exact methodology"}}

Evaluate whether the claimed metric is supported by the candidate's own answer.
