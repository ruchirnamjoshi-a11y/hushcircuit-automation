"""Gemini-based content generation for the manifestation/affirmation song
track (pipeline.manifestation_video does the audio/video generation and
assembly). Two things are generated per video, both via Gemini so this
scales to a new song every day without hand-authoring:

1. Lyrics + a music-style prompt (generate_lyrics) -- alternates between two
   themes (general motivation vs. money/abundance affirmations) daily.
2. A visual scene description per UNIQUE lyric line, with as many distinct
   pose/angle variants as that line repeats in the song (generate_line_scenes)
   -- so a 4x-repeated chorus gets 4 different shots instead of the same
   photo shown 4 times. This replaces hand-typing a line->image mapping
   (which doesn't scale past one specific, already-known song).
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from datetime import date
from pathlib import Path

import requests

from pipeline.config import GEMINI_API_KEY, GEMINI_MODEL
from pipeline.state import STATE_DIR

REQUEST_TIMEOUT_SECONDS = 120

# Songs written on the spot (empty queue) leave no file behind, so there was
# no record anywhere of what's already been produced, and nothing analogous
# to story_writer's _existing_titles avoid-repeat check. Confirmed in
# production: the channel published "Money Comes To Me Easily" twice and
# three separate "I'm unstoppable"-themed songs within one week, because
# Gemini had zero signal that these concepts already existed. This is a
# small persisted history (title + hook phrase per past video) so the
# prompt can tell it what to avoid, same intent as every other track's
# dedup, just backed by its own file instead of the shared queue.
TITLE_HISTORY_PATH = STATE_DIR / "manifestation_history.json"
TITLE_HISTORY_MAX = 30


def _load_title_history() -> list[str]:
    if not TITLE_HISTORY_PATH.exists():
        return []
    try:
        return json.loads(TITLE_HISTORY_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return []


def _save_title_history(entries: list[str]) -> None:
    TITLE_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    TITLE_HISTORY_PATH.write_text(
        json.dumps(entries[-TITLE_HISTORY_MAX:], ensure_ascii=False, indent=2)
    )

# 503 (Service Unavailable) observed repeatedly in production CI runs (every
# scheduled run failed on 2026-08-23 from this alone) -- genuinely transient,
# but this call had no retry at all, so it failed the whole job on one bad
# moment even though every other track had already succeeded or correctly
# skipped. Same pattern as pipeline.story_writer's _call_gemini_raw.
GEMINI_503_MAX_RETRIES = 3
GEMINI_503_RETRY_DELAY_SECONDS = 15

THEMES = {
    "motivation": (
        "General motivational/manifestation affirmations: resilience, "
        "confidence, unstoppable energy, turning struggle into strength. "
        "Not about money specifically."
    ),
    "money": (
        "Money/abundance affirmations: attracting wealth and financial "
        "freedom, e.g. 'money comes to me easily', 'I am a magnet for "
        "abundance', 'I am wealthy'. Confident, positive, never desperate "
        "or grasping in tone -- the abundance is already assumed, not "
        "begged for."
    ),
}


def pick_theme(day_index: int) -> str:
    """Deterministic daily alternation (not random) so two consecutive runs
    on the same day index always agree, and coverage of both themes is even
    over time rather than left to chance."""
    return "money" if day_index % 2 == 1 else "motivation"


LYRICS_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "style_tags": {"type": "string"},
        "lyrics": {"type": "string"},
        "hook_phrase": {"type": "string"},
    },
    "required": ["title", "style_tags", "lyrics", "hook_phrase"],
}

LYRICS_PROMPT_TEMPLATE = """You are writing lyrics for a short (~165 second) daily affirmation/\
manifestation song for a YouTube channel. The song is sung, not spoken -- \
simple, rhyming, highly repetitive, built around one short hook phrase \
repeated as the chorus (so listeners absorb it on repeat, like real pop \
hooks). Confident and uplifting throughout -- even a "things were hard" \
opening line must resolve to hope within that same line, never stay bleak.

Write like a real songwriter, not a greeting card: concrete little pictures \
from everyday life (coffee, a porch, a phone call, shoes by the door), a bit \
of humour or surprise, rhymes that aren't the first ones that come to mind. \
Banned because every song so far has used them: shadows falling or fading, \
standing tall, doubts or clouds fading, doors open wide, golden light, \
"shining bright", soaring, wings, "day by day", living in luxury. And pick a \
different musical style each time (funk, country, R&B, afrobeats, dance, \
piano ballad, folk, gospel, reggae...), not acoustic pop by default.

THEME
{theme_guidance}

STRUCTURE (use these exact section tags on their own line, matching ACE-Step's \
lyric format):
[verse]
4 short lines
[verse]
4 short lines
[chorus]
4 short lines built around ONE hook phrase, repeated with slight variation
[verse]
4 short lines
[chorus]
(repeat the same chorus)
[bridge]
2 short lines
[chorus]
(repeat the same chorus)
[outro]
2 short lines, echoing the hook phrase

OUTPUT
- "title": short video title.
- "style_tags": comma-separated simple descriptive tags for the music style \
(genre, instruments, mood, tempo feel) -- plain descriptive words only, \
NOT genre-jargon like "four-on-the-floor", and do NOT specify an exact BPM \
number (the model doesn't reliably follow requested tempo).
- "lyrics": the full lyrics text with [section] tags as shown above.
- "hook_phrase": the short repeated hook phrase on its own, e.g. "I'm unstoppable".
"""


class GeminiUnavailable(RuntimeError):
    """Gemini stayed unreachable/overloaded/rate-limited through every retry
    (confirmed live on 2026-08-25: read timeouts and 503s spanning
    09:55-20:59 UTC; confirmed again on 2026-08-26 05:20 UTC with a 429 --
    the 503/timeout handling below didn't cover that status code, so it
    still fell through to a hard failure even after the first fix). This is
    Google's service having a bad stretch or this key's free-tier request
    rate being hit, not a defect in this code -- run_daily.py treats it the
    same as CloudflareQuotaExhausted/ZeroGPUQuotaExhausted: skip this track,
    don't fail the whole job, retry on the next scheduled run."""


def _call_gemini(prompt: str, schema: dict) -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema},
    }
    for attempt in range(GEMINI_503_MAX_RETRIES + 1):
        try:
            response = requests.post(url, params={"key": GEMINI_API_KEY}, json=body, timeout=REQUEST_TIMEOUT_SECONDS)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            # A read timeout raises before any response exists, so it never
            # reaches the status_code check below and skipped this retry
            # loop entirely (confirmed in production: run 32834495308 hit
            # this exact ReadTimeoutError, uncaught, right after the 503
            # retry logic above was added for a *different* failure mode).
            if attempt < GEMINI_503_MAX_RETRIES:
                time.sleep(GEMINI_503_RETRY_DELAY_SECONDS)
                continue
            raise GeminiUnavailable(f"Gemini timed out or dropped the connection on every retry: {e}") from e
        if response.status_code in (429, 503):
            if attempt < GEMINI_503_MAX_RETRIES:
                time.sleep(GEMINI_503_RETRY_DELAY_SECONDS)
                continue
            raise GeminiUnavailable(
                f"Gemini returned {response.status_code} on every retry: {response.text[:200]}"
            )
        response.raise_for_status()
        data = response.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)


def generate_lyrics(
    theme: str, avoid_titles: list[str] | None = None, lessons: list[str] | None = None,
) -> dict:
    """Returns {title, style_tags, lyrics, hook_phrase}. `theme` must be a
    key in THEMES (see pick_theme for the daily-alternation policy).
    `avoid_titles` is past titles/hook phrases (see _load_title_history) --
    without this, nothing stopped Gemini reconverging on the same handful
    of obvious hooks ("I am unstoppable", "money comes to me easily") run
    after run. `lessons` is real performance feedback (see
    pipeline.feedback.evaluate_pending_videos) -- a HIT says lean into that
    angle, a FLOP says avoid it, both grounded in actual view counts."""
    if theme not in THEMES:
        raise ValueError(f"unknown theme {theme!r}, expected one of {list(THEMES)}")
    prompt = LYRICS_PROMPT_TEMPLATE.format(theme_guidance=THEMES[theme])
    if avoid_titles:
        prompt += (
            "\n\nAVOID REPEATING PAST SONGS\nDo not reuse any of these previous titles or hook "
            "phrases, and write a genuinely different core angle -- not just a reworded restatement "
            "of the same idea (e.g. if a past hook was about being unstoppable, don't write another "
            "unstoppable/unbreakable/nothing-stops-me song; find a different facet of the theme):\n"
            + "\n".join(f"- {t}" for t in avoid_titles)
        )
    if lessons:
        prompt += (
            "\n\nLESSONS FROM PAST PERFORMANCE (real view data, not a guess)\n"
            + "\n".join(f"- {lesson}" for lesson in lessons)
        )
    return _call_gemini(prompt, LYRICS_SCHEMA)


def extract_lyric_lines(lyrics_text: str) -> list[str]:
    """Strips [section] tags and blank lines, returning the sung lines in
    order (duplicates kept -- a repeated chorus appears multiple times,
    which is exactly what count_line_repeats/generate_line_scenes need)."""
    lines = []
    for raw in lyrics_text.splitlines():
        line = raw.strip()
        if not line or re.match(r"^\[.*\]$", line):
            continue
        lines.append(line)
    return lines


SCENE_SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "line": {"type": "string"},
                    "scenes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["line", "scenes"],
            },
        }
    },
    "required": ["lines"],
}

SCENE_PROMPT_TEMPLATE = """You are describing visual scenes for a manifestation/affirmation music \
video. There is ONE consistent on-screen character throughout the whole \
video: {character_description}

For each lyric line below, write {repeat_note} distinct visual scene \
description(s) -- setting, the character's pose/action, camera framing -- \
that match that line's meaning and emotional tone. Tone must stay \
confident, resilient, and uplifting even for lines about a hard moment \
(e.g. calm/composed, NEVER genuinely sad or depressed-looking). Each scene \
description should be ONE sentence, concrete and filmable, and should NOT \
repeat the character description (that's added separately) -- just the \
setting/pose/action/expression. Where a line repeats multiple times in the \
song, give that many DIFFERENT scenes (different angle, pose, or setting) \
so repeats don't look identical on screen.

LINES (each with its repeat count in the song):
{line_list}

Return one entry per UNIQUE line, with exactly as many "scenes" as its \
repeat count.
"""


def count_line_repeats(lines: list[str]) -> dict[str, int]:
    """Case/whitespace-insensitive repeat counts, keyed by the ORIGINAL
    (first-seen) casing/text so results plug straight back into matching
    against the original lyrics."""
    counts: Counter[str] = Counter()
    first_seen: dict[str, str] = {}
    for line in lines:
        key = line.lower().strip()
        counts[key] += 1
        first_seen.setdefault(key, line)
    return {first_seen[key]: n for key, n in counts.items()}


def generate_line_scenes(lines: list[str], character_description: str) -> dict[str, list[str]]:
    """Returns {line_text: [scene_description, ...]} with one entry per
    UNIQUE line and len(scenes) == that line's repeat count in the song."""
    repeats = count_line_repeats(lines)
    line_list = "\n".join(f'- "{line}" (repeats {n}x)' for line, n in repeats.items())
    repeat_note = "as many" if len(repeats) > 1 else "that many"
    prompt = SCENE_PROMPT_TEMPLATE.format(
        character_description=character_description, repeat_note=repeat_note, line_list=line_list,
    )
    raw = _call_gemini(prompt, SCENE_SCHEMA)

    result: dict[str, list[str]] = {}
    returned_by_key = {entry["line"].lower().strip(): entry["scenes"] for entry in raw.get("lines", [])}
    for line, n in repeats.items():
        scenes = returned_by_key.get(line.lower().strip(), [])
        if len(scenes) < n:
            # Gemini under-returned variants for this line -- pad by cycling
            # what it did give us rather than failing the whole run; still
            # better than one hand-typed default bucket for everything.
            if not scenes:
                scenes = [f"{line} -- a confident, uplifting moment"]
            scenes = [scenes[i % len(scenes)] for i in range(n)]
        result[line] = scenes[:n]
    return result


# --- whole songs, and the stockpile of them --------------------------------
#
# A song = lyrics + the pictures to draw for each line, as plain JSON. Ones
# waiting in scripts_queue/pending/manifestation/ are used first, so Gemini
# having a bad day can't stop the channel; with none waiting, one is written
# on the spot.

SONG_KEYS = ("id", "theme", "title", "style_tags", "lyrics", "hook_phrase", "scenes")
MAX_SONG_ATTEMPTS = 4


def _plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def is_repeat(song: dict, history: list[str]) -> bool:
    """Same title or same hook as a past song. The prompt already asks for
    something new, but Gemini doesn't always listen ("Plant Your Seeds Of
    Joy" went out twice). History entries look like "Title | Extra (hook)"."""
    title, hook = _plain(song["title"].split("|")[0]), _plain(song["hook_phrase"])
    for entry in history:
        past_title, _, past_hook = entry.rpartition(" (")
        if title == _plain(past_title.split("|")[0]) or hook == _plain(past_hook):
            return True
    return False


def history_entry(song: dict) -> str:
    return f"{song['title']} ({song['hook_phrase']})"


def write_song(
    theme: str, character_description: str, history: list[str] | None = None, lessons: list[str] | None = None,
) -> dict:
    history = list(history or [])
    for _ in range(MAX_SONG_ATTEMPTS):
        song = generate_lyrics(theme, avoid_titles=history, lessons=lessons)
        lines = extract_lyric_lines(song["lyrics"])
        if not is_repeat(song, history) and 14 <= len(lines) <= 40:
            break
        print(f"[manifestation] Not using {song['title']!r} (a repeat, or the wrong length) -- writing another")
        history.append(history_entry(song))
    slug = _plain(song["title"].split("|")[0]).replace(" ", "-")[:50]
    return {
        "id": f"{date.today().isoformat()}-{slug}", "theme": theme, **song,
        "scenes": generate_line_scenes(lines, character_description),
    }


def load_next_pending_song(queue_dir: Path) -> tuple[Path, dict] | None:
    for path in sorted(queue_dir.glob("*.json")):
        try:
            song = json.loads(path.read_text())
            missing = [k for k in SONG_KEYS if not song.get(k)]
            if not missing:
                return path, song
            print(f"::warning::Skipping unusable song {path.name}: missing {missing}")
        except ValueError as e:
            print(f"::warning::Skipping unusable song {path.name}: {e}")
    return None
