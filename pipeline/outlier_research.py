"""Finds real, currently well-performing YouTube Shorts matching a track's
niche and extracts reusable hook patterns from their titles, fed into
story_writer's prompt as grounding for topic choice -- instead of writing
with a premise invented completely cold every time. Adapted from a design
idea in a third-party repo (Amanshakya-code/BitsLogicReelAutomation)'s
Research/Hook agents, built against our own existing YouTube Data API +
Gemini stack rather than their browser-automation-driven one.

Simpler than their version on purpose: ranks search results by view count
directly (order="viewCount") rather than computing each discovered
channel's own "normal" to find relative outliers -- that would need an
extra API call per channel. Good enough signal for "what's working in this
niche right now" without the added cost/complexity.

search.list costs 100 quota units/call -- cheap against the shared
10,000/day budget run ONCE PER TRACK PER WEEK (the weekly refill's
cadence), not daily.

Uses a plain API key (YOUTUBE_API_KEY), not one of the per-track OAuth
tokens -- search.list is a generic public read endpoint, not tied to any
one channel, and confirmed live (2026-12-06) that our existing OAuth
tokens (scoped to youtube.upload + yt-analytics.readonly) get a 403
"insufficient authentication scopes" calling it.
"""

from __future__ import annotations

import json
from pathlib import Path

from googleapiclient.discovery import build

from pipeline.config import ROOT_DIR, Track, YOUTUBE_API_KEY
from pipeline.story_writer import _call_gemini_raw

HOOKS_DIR = ROOT_DIR / "scripts_queue" / "state" / "hooks"
SEARCH_MAX_RESULTS = 10
HOOK_COUNT = 5

HOOK_EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "hooks": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Reusable opening-hook patterns, not full plots",
        },
    },
    "required": ["hooks"],
}


def _hooks_path(track_key: str) -> Path:
    return HOOKS_DIR / f"{track_key}.json"


def _search_top_videos(query: str, max_results: int = SEARCH_MAX_RESULTS) -> list[str]:
    """Returns just the titles of the top videos by view count matching
    `query` -- the title is what carries the hook/angle; this never reads
    the video content itself."""
    youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
    response = youtube.search().list(
        q=query, part="snippet", type="video", order="viewCount",
        videoDuration="short", maxResults=max_results,
    ).execute()
    return [item["snippet"]["title"] for item in response.get("items", [])]


def _extract_hooks(titles: list[str]) -> list[str]:
    if not titles:
        return []
    prompt = (
        "Here are titles of currently well-performing short-form videos in one niche:\n"
        + "\n".join(f"- {t}" for t in titles)
        + f"\n\nExtract {HOOK_COUNT} reusable HOOK PATTERNS (the opening angle/structure that "
        "grabs attention -- e.g. 'a shocking confession in the first line', 'a countdown "
        "framing', 'a direct second-person challenge') that a scriptwriter could reuse for a "
        "DIFFERENT story in the same niche. Not full titles or plots -- just the pattern."
    )
    result = _call_gemini_raw(prompt, HOOK_EXTRACTION_SCHEMA)
    return result.get("hooks", [])


def research_outliers(track: Track) -> list[str]:
    """Searches for currently well-performing videos matching
    track.research_query, extracts hook patterns, and persists them for
    get_recent_hooks to read. No-op (returns []) if the track has no
    research_query configured, or YOUTUBE_API_KEY isn't set yet."""
    if not track.research_query or not YOUTUBE_API_KEY:
        return []
    titles = _search_top_videos(track.research_query)
    hooks = _extract_hooks(titles)
    if hooks:
        path = _hooks_path(track.key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(hooks, indent=2))
    return hooks


def get_recent_hooks(track_key: str) -> list[str]:
    """Hook patterns from the most recent research_outliers run -- meant
    to be folded into story_writer.generate_stories' Gemini prompt."""
    path = _hooks_path(track_key)
    return json.loads(path.read_text()) if path.exists() else []
