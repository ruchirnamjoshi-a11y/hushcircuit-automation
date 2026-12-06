from unittest.mock import patch

from pipeline.fact_check import fact_check_math_script
from pipeline.math_scripts import MathScript


def _script(**overrides):
    defaults = dict(
        id="test-script",
        title="A Fast Way to Multiply by 11",
        description="test",
        piece="step_chain",
        narration_lines=["72 times 11 is 792"],
        params={"answer": "792"},
    )
    defaults.update(overrides)
    return MathScript(**defaults)


def test_fact_check_passes_correct_script():
    with patch("pipeline.fact_check._call_gemini_raw", return_value={"passed": True, "issues": []}):
        result = fact_check_math_script(_script())

    assert result.passed is True
    assert result.issues == []


def test_fact_check_flags_inconsistent_claim():
    fake_response = {
        "passed": False,
        "issues": ["narration says 792 but params show answer: 793"],
    }
    with patch("pipeline.fact_check._call_gemini_raw", return_value=fake_response):
        result = fact_check_math_script(_script(params={"answer": "793"}))

    assert result.passed is False
    assert len(result.issues) == 1
    assert "793" in result.issues[0]


def test_fact_check_prompt_includes_narration_and_params():
    captured = {}

    def fake_call(prompt, schema):
        captured["prompt"] = prompt
        return {"passed": True, "issues": []}

    with patch("pipeline.fact_check._call_gemini_raw", side_effect=fake_call):
        fact_check_math_script(_script())

    assert "72 times 11 is 792" in captured["prompt"]
    assert "'answer': '792'" in captured["prompt"]
