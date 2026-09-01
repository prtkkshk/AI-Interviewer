from app.ai.prompts import load_prompt


def test_pushback_fairness_rule_present():
    """Assert all pushback prompts have fairness rule and no demeaning phrasing patterns."""
    pushback_prompts = [
        "pushback_probe",
        "pushback_constraint",
        "pushback_tradeoff",
        "pushback_prioritize",
        "pushback_deescalate",
    ]

    demeaning_patterns = [
        "wrong",
        "bad",
        "terrible",
        "stupid",
        "ignorant",
        "failed",
        "poor",
    ]

    for p_name in pushback_prompts:
        prompt = load_prompt(p_name)
        text = prompt.body.lower()

        # Must contain the rule
        assert (
            "challenge the reasoning, never the person" in text
            or "challenge the reasoning gently, never the person" in text
        )
        assert "dismissive or demeaning phrasing" in text

        # Must not contain actual demeaning instructions
        for pattern in demeaning_patterns:
            assert pattern not in text, f"Prompt {p_name} contains forbidden pattern: {pattern}"


def test_pushback_close_neutral():
    prompt = load_prompt("pushback_close")
    text = prompt.body.lower()
    assert "neutral" in text
    assert "verdict" in text
