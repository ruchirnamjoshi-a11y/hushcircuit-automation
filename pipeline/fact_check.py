"""Fact-checks a math_explainers script's factual claims before it gets
queued/used. Adapted from a design idea in a third-party repo
(Amanshakya-code/BitsLogicReelAutomation) that web-searches every claim in
a story script and sends it back for a rewrite on a major flag -- our
version is narrower on purpose: story tracks (teens/adults/women/hero_saga)
are fiction, so there's nothing factual to check there. math_explainers is
the one track that states real numeric facts (a trick, a theorem, an
arithmetic result), so a wrong claim there is a real, embarrassing bug, not
a stylistic nitpick -- this exists to catch that before a script ships, not
to second-guess narrative choices.

No web search needed either: math facts are independently checkable by the
model itself (arithmetic, well-known theorems), so this is one Gemini call
per script, not a research pass.
"""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.math_scripts import MathScript
from pipeline.story_writer import _call_gemini_raw

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "issues": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific factual/arithmetic errors found, empty if passed=true",
        },
    },
    "required": ["passed", "issues"],
}


@dataclass
class FactCheckResult:
    passed: bool
    issues: list[str]


def fact_check_math_script(script: MathScript) -> FactCheckResult:
    """One Gemini call verifying every numeric/factual claim in the
    script's title, description, narration_lines, and params against each
    other and against real math -- not a style or narrative review."""
    prompt = (
        "You are a strict math fact-checker reviewing a short educational video "
        "script before it ships. Verify every numeric claim and arithmetic result "
        "below is actually correct, and that the narration, title, and the visual "
        "params all agree with each other (same numbers, same final answer).\n\n"
        f"Title: {script.title}\n"
        f"Description: {script.description}\n"
        f"Narration lines:\n" + "\n".join(f"- {line}" for line in script.narration_lines) + "\n\n"
        f"Visual params (drives the on-screen animation, must match the narration): {script.params}\n\n"
        "Return passed=true only if every claim and every number is verifiably correct "
        "and internally consistent. List every specific error in `issues` (e.g. "
        "'narration says 47 times 99 is 4653 but the params show answer: 4635' or "
        "'6 squared plus 8 squared is 100, not 102 as stated'). Empty issues list if passed=true."
    )
    result = _call_gemini_raw(prompt, RESPONSE_SCHEMA)
    return FactCheckResult(passed=result["passed"], issues=result.get("issues", []))
