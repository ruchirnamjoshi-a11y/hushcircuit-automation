"""Scripts for the doodle track (Fun By Math): what's said, and what's drawn
while it's being said. One short sentence per drawing -- the picture changes
every ~2.5 seconds and shows exactly what the sentence is about.

Scripts come from scripts_queue/pending/<track>/ if any are waiting (hand-
written ones go first), otherwise Gemini writes a fresh one on the spot, so
the channel can't go quiet because somebody forgot to refill a queue.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

from pipeline.config import QUEUE_PENDING_DIR, QUEUE_USED_DIR, Track
from pipeline.feedback import get_recent_lessons
from pipeline.manifestation_lyrics import GeminiUnavailable
from pipeline.story_writer import _call_gemini_raw

# Flash writes noticeably better scripts than the Flash-Lite used elsewhere;
# Flash-Lite is only the fallback when Flash is rate-limited.
SCRIPT_MODELS = ("gemini-flash-latest", "gemini-flash-lite-latest")
MAX_ATTEMPTS = 4

DRAWN_KINDS = {"host", "scene"}  # AI-illustrated
EXACT_KINDS = {"card", "dots", "pie", "grid", "hand"}  # drawn by code, so the maths is always right


class DoodleScriptError(ValueError):
    pass


class DoodleScriptRejected(RuntimeError):
    """Every attempt at writing a script failed review -- better to post
    nothing this run and try again next run than post something wrong."""


@dataclass
class Shot:
    narration: str
    kind: str
    visual: str = ""  # host/scene: what to draw
    text: str = ""  # card: what to write (\n for several lines, revealed one at a time)
    rows: int = 0  # dots
    cols: int = 0  # dots
    slices: int = 0  # pie
    highlight: int = 0  # dots/pie: how many are coloured in
    numbers: list[int] = field(default_factory=list)  # grid
    highlights: list[int] = field(default_factory=list)  # grid: which of them are coloured in
    claims: list[int] = field(default_factory=list)  # pipeline.research: which sourced claims this line rests on


@dataclass
class DoodleScript:
    id: str
    title: str
    description: str
    shots: list[Shot]
    tags: list[str] = field(default_factory=list)

    @property
    def narration(self) -> str:
        return " ".join(s.narration for s in self.shots)


def to_dict(script: DoodleScript) -> dict:
    data = asdict(script)
    data["shots"] = [{k: v for k, v in s.items() if v not in ("", 0, [])} for s in data["shots"]]
    return data


def problems(script: DoodleScript) -> list[str]:
    """Everything structurally wrong with a script, phrased so it can be
    handed straight back to the model as rewrite instructions."""
    found = []
    words = len(script.narration.split())
    if not 110 <= words <= 185:
        found.append(f"narration is {words} words in total; it must be 130-170")
    if not 16 <= len(script.shots) <= 26:
        found.append(f"there are {len(script.shots)} shots; there must be 18-24")
    drawn = sum(s.kind in DRAWN_KINDS for s in script.shots)
    if drawn > 19:
        found.append(f"{drawn} shots are host/scene drawings; use at most 18, and make the rest card/dots/pie/grid")
    if script.shots and len(script.shots[0].narration.split()) > 12:
        found.append("the first shot's narration must be 12 words or fewer")
    run = 0
    for i, s in enumerate(script.shots, 1):
        run = run + 1 if s.kind in EXACT_KINDS else 0
        if run == 4:
            found.append(f"shots {i - 3}-{i} are four card/dots/pie/grid shots in a row; break them up with a scene or host")
    for i, s in enumerate(script.shots, 1):
        n = len(s.narration.split())
        if not 1 <= n <= 19:
            found.append(f"shot {i} narration is {n} words; keep every shot to 2-16 words")
        if re.search(r"[\d×÷+=%*/^]", s.narration):
            found.append(f"shot {i} narration has digits or symbols; spell everything out as it's spoken")
        if s.kind not in DRAWN_KINDS | EXACT_KINDS:
            found.append(f"shot {i} has unknown kind {s.kind!r}")
        elif s.kind in DRAWN_KINDS and not s.visual:
            found.append(f"shot {i} is a {s.kind} shot with no visual")
        elif s.kind == "card" and not (0 < len(s.text) and all(len(x) <= 16 for x in s.text.split("\n")) and s.text.count("\n") <= 3):
            found.append(f"shot {i} is a card; its text must be 1-4 lines of at most 16 characters")
        elif s.kind == "dots" and not (1 <= s.rows <= 12 and 1 <= s.cols <= 12 and 0 <= s.highlight <= s.rows * s.cols):
            found.append(f"shot {i} dots has rows={s.rows}, cols={s.cols}, highlight={s.highlight}: rows and cols must "
                         "each be 1-12 and highlight at most rows*cols; for a bigger number use a card instead")
        elif s.kind == "pie" and not (2 <= s.slices <= 24 and 0 <= s.highlight <= s.slices):
            found.append(f"shot {i} pie needs slices between 2 and 24")
        elif s.kind == "grid" and not (2 <= len(s.numbers) <= 50 and set(s.highlights) <= set(s.numbers)):
            found.append(f"shot {i} grid needs 2-50 numbers, and highlights must all be among them")
    return found


def _dots_too_big_to_card(shot: Shot) -> None:
    """Gemini keeps asking for dot grids bigger than 12x12 when a number gets
    big (128 layers, 1024 people) and doesn't fix it when told to, which
    sank every draft in the Dec 18-22 runs. Show the number as a card
    instead; the review step still checks the card agrees with the line."""
    if shot.kind != "dots" or (1 <= shot.rows <= 12 and 1 <= shot.cols <= 12):
        return
    if shot.rows >= 1 and shot.cols >= 1:
        text = f"{shot.rows} x {shot.cols}\n= {shot.rows * shot.cols:,}"
    elif shot.highlight >= 1:
        text = f"{shot.highlight:,}"
    else:
        return  # nothing to go on: leave it for problems() to send back
    if all(len(line) <= 16 for line in text.split("\n")):
        shot.kind, shot.text, shot.rows, shot.cols, shot.highlight = "card", text, 0, 0, 0


def validate(data: dict) -> DoodleScript:
    for key in ("id", "title", "description", "shots"):
        if not data.get(key):
            raise DoodleScriptError(f"doodle script missing {key!r}")
    allowed = Shot.__dataclass_fields__.keys()
    try:
        shots = [Shot(**{k: v for k, v in s.items() if k in allowed and v is not None}) for s in data["shots"]]
    except TypeError as e:
        raise DoodleScriptError(f"malformed shot: {e}") from e
    for shot in shots:  # the few maths symbols the handwriting font doesn't have
        for symbol, plain in {"√": "root ", "≈": "~", "π": "pi", "−": "-"}.items():
            shot.text = shot.text.replace(symbol, plain)
        _dots_too_big_to_card(shot)
    script = DoodleScript(data["id"], data["title"], data["description"], shots, list(data.get("tags", [])))
    found = problems(script)
    if found:
        raise DoodleScriptError("; ".join(found))
    return script


def load_next_pending(queue_dir: Path) -> Optional[tuple[Path, DoodleScript]]:
    for path in sorted(queue_dir.glob("*.json")):
        try:
            return path, validate(json.loads(path.read_text()))
        except ValueError as e:  # one bad file mustn't block the ones behind it
            print(f"::warning::Skipping unusable script {path.name}: {e}")
    return None


# --- writing new ones -----------------------------------------------------

SCRIPT_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "description": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "shots": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "narration": {"type": "string"},
                    "kind": {"type": "string", "enum": ["host", "scene", "card", "dots", "pie", "grid"]},
                    "visual": {"type": "string"},
                    "text": {"type": "string"},
                    "rows": {"type": "integer"},
                    "cols": {"type": "integer"},
                    "slices": {"type": "integer"},
                    "highlight": {"type": "integer"},
                    "numbers": {"type": "array", "items": {"type": "integer"}},
                    "highlights": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["narration", "kind"],
            },
        },
    },
    "required": ["title", "description", "tags", "shots"],
}

IDEAS_SCHEMA = {
    "type": "object",
    "properties": {
        "ideas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "question": {"type": "string"},
                    "surprising_answer": {"type": "string"},
                    "second_twist": {"type": "string"},
                },
                "required": ["title", "question", "surprising_answer", "second_twist"],
            },
        },
        "best_index": {"type": "integer"},
    },
    "required": ["ideas", "best_index"],
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["passed", "issues"],
}

IDEAS_PROMPT = """You pick topics for "Fun By Math", a YouTube Shorts channel of one-minute stick-figure \
cartoons about the surprising stories and puzzles hiding in numbers.

Give 8 ideas. A good one:
- starts from something everybody sees, uses or believes ("why are there 60 seconds in a minute?", \
"is 91 prime? most people say yes", "why is a pizza box square?")
- has a TRUE, well-documented answer most people don't know, and then a second twist
- can be explained fully in one minute to a curious 12-year-old, with no formulas
- can be drawn: people, places, objects, animals, inventions
Mix history of everyday numbers, puzzles that fool people, nature, money, games, sports, and real-life uses.
Do NOT pitch a lesson ("how to multiply by 9") or anything whose popular story is a myth or is disputed, \
unless the myth being wrong IS the twist.
The answer itself must BE maths -- a number, a pattern, a probability, a shape, a calculation. A fun fact \
about psychology, engineering or everyday life with no maths in the explanation (like whether elevator \
buttons work) is the wrong channel, however good it is.

Already done, so don't repeat these or anything close to them:
{avoid}
{lessons}
Then set best_index (0-7) to the one a bored teenager would be least able to scroll past."""

PICTURE_RULES = """EVERY SHOT HAS ONE PICTURE, showing precisely what that line says:
- "host": our main character (a blue-haired stick figure with glasses) alone on white, doing something. \
Put the action and emotion in `visual` ("shrugging with a confused face"). Use 4-6 times, never twice running.
- "scene": a full cartoon scene. `visual` describes place, characters, action and props in one vivid \
sentence. Use 8-12 times, each in a different setting. Illustrators draw words, flags, maps, clock faces, \
calendars, dice, playing cards, screens, finger-counting and exact quantities WRONG, so never ask for those: \
no writing, no digits, no "exactly seven". The picture must plainly show what the line says, not a \
pretty place loosely related to it; if a line has no obvious picture, make it a host or card shot. No real person's name; describe them ("an old greek man with a \
white beard in a toga"). Nothing gory or frightening.
- "card": big handwritten text in `text`, for the key number, sum or word. At most 16 characters per line, \
up to 4 lines, which appear one at a time ("47 x 99", "4700\\n- 47\\n= 4653"). Use 3-6 times, never more than three running.
- "dots": a grid of `rows` by `cols` dots (max 12 each), the first `highlight` coloured in.
- "pie": a circle cut into `slices` equal pieces, the first `highlight` coloured in.
- "grid": a list of actual `numbers` (max 50) with the special ones listed in `highlights`.
Anything where a QUANTITY matters must be card, dots, pie or grid -- never scene or host. At most 18 \
host+scene shots.

"""

SCRIPT_PROMPT = """Write a one-minute cartoon Short for the YouTube channel "Fun By Math".

Topic: {title}
The question: {question}
The answer: {answer}
The twist: {twist}

HOW IT SHOULD SOUND
A sharp, funny friend telling you something wild -- never a teacher. Short plain sentences. Contractions. \
Talk to "you". Concrete people, places, dates and objects. A dry joke or two. No "did you know", no \
"welcome", no "let's dive in", no "fascinating", no "imagine", no rhetorical padding, no asking to subscribe.

SHAPE
- Shot 1: at most 8 words, about something the viewer can picture. Shots 2-4 turn it into a question that \
nags, ending on the question itself.
- Then the story, one fact at a time, each making the next one necessary. Show the actual maths happening \
at least once, with real numbers.
- About two-thirds through, a turn ("But here's the weird part.") into the twist.
- The last line lands: it calls back to the opening and changes how the viewer sees it.
- 18 to 24 shots, 130-170 spoken words in total. Each shot is ONE sentence or clause of 3-14 words. Spell \
out every number the way it's said aloud ("seventeen ninety-three", "forty-nine"). No digits or symbols in narration.

""" + PICTURE_RULES + """Title: under 60 characters, a curiosity question or claim in plain words, no emoji, no hashtags.
Description: two friendly sentences plus "New math doodles every day." Tags: 8 short search phrases.

Here's the narration of one that worked, for rhythm (don't reuse its content):
"Look at a clock. | Sixty seconds. Sixty minutes. | But you count everything else in tens. | So why does time \
run on sixty? | Blame the Babylonians. | Four thousand years ago, they pressed their numbers into clay. | And \
they counted in sixties. | ... | But here's why it stuck. | Sixty splits perfectly into halves, thirds, \
quarters, fifths, and sixths. | Now try splitting a hundred into thirds. | It's a mess. | France tried it \
anyway. | In seventeen ninety-three, they ordered ten-hour days, with a hundred minutes in every hour. | \
Almost nobody used it. | Within two years, it was gone. | So every time you check the time, | you're still \
counting on a Babylonian's fingers."
{fixes}"""

REVIEW_PROMPT = """You are the fact-checker and editor for a maths channel. Nothing wrong may go out. Check this script:

{script}

Fail it (passed=false, with specific fixable issues) if ANY of these is true:
- a number, sum, date, name or historical claim is wrong, or is a popular myth or disputed and not flagged as \
such ("one theory says")
- the on-screen text, dots, pie or grid disagrees with the narration, or the arithmetic doesn't work out
- a step of the explanation is missing, so a 12-year-old would not actually understand WHY the answer is true
- it's boring: a lecture, no real surprise, or the ending just trails off
- a `scene` or `host` picture doesn't match its line, or asks for writing, digits, flags or an exact count
Work every sum out yourself. Don't nitpick taste; if it's accurate, clear and lands, pass it with an empty issues list."""


def ask(prompt: str, schema: dict, image_jpeg: Optional[bytes] = None) -> dict:
    for model in SCRIPT_MODELS:
        try:
            return _call_gemini_raw(prompt, schema, model=model, image_jpeg=image_jpeg)
        except GeminiUnavailable as e:
            print(f"[doodle] {model} unavailable: {e}")
            last = e
    raise last


def past_titles(track_key: str) -> list[str]:
    titles = []
    for directory in (QUEUE_USED_DIR / track_key, QUEUE_PENDING_DIR / track_key):
        for path in sorted(directory.glob("*.json")):
            titles.append(json.loads(path.read_text()).get("title", path.stem))
    return titles


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50]


def review(script: DoodleScript) -> list[str]:
    result = ask(REVIEW_PROMPT.format(script=json.dumps(to_dict(script), indent=1)), REVIEW_SCHEMA)
    return [] if result["passed"] else (result["issues"] or ["it failed review without saying why"])


def generate_doodle_script(track: Track) -> DoodleScript:
    """Pick a topic, write it, check its structure and its facts, and send
    it back with notes until it passes. Two rewrites per topic, then a
    different topic."""
    avoid = past_titles(track.key)
    lessons = get_recent_lessons(track.key)
    lesson_text = "\nWhat the audience has told us so far:\n" + "\n".join(f"- {x}" for x in lessons) if lessons else ""
    for topic_number in range(2):
        pitch = ask(
            IDEAS_PROMPT.format(avoid="\n".join(f"- {t}" for t in avoid) or "- (none yet)", lessons=lesson_text),
            IDEAS_SCHEMA,
        )
        idea = pitch["ideas"][pitch["best_index"] if 0 <= pitch["best_index"] < len(pitch["ideas"]) else 0]
        print(f"[{track.key}] Topic: {idea['title']}")
        fixes = ""
        for attempt in range(MAX_ATTEMPTS // 2 + 1):
            data = ask(
                SCRIPT_PROMPT.format(
                    title=idea["title"], question=idea["question"], answer=idea["surprising_answer"],
                    twist=idea["second_twist"], fixes=fixes,
                ),
                SCRIPT_SCHEMA,
            )
            data["id"] = f"{date.today().isoformat()}-{_slug(data['title'])}"
            try:
                script = validate(data)
                notes = review(script)
            except DoodleScriptError as e:
                script, notes = None, [str(e)]
            if not notes:
                return script
            print(f"[{track.key}] Draft {attempt + 1} sent back: {'; '.join(notes)[:400]}")
            fixes = ("\nYour previous draft was rejected. Rewrite it, fixing every one of these:\n"
                     + "\n".join(f"- {n}" for n in notes)
                     + "\n\nThe previous draft:\n" + json.dumps(data.get("shots"), ensure_ascii=False))
        avoid.append(idea["title"])
    raise DoodleScriptRejected("no draft passed review")
