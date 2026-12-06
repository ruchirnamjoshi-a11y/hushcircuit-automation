"""Closes the performance feedback loop: records which video came from
which script, then a few days later pulls its real view count and writes a
lesson (flop) or logs a hit, fed back into future generation. Adapted from
a design idea in a third-party repo (Amanshakya-code/BitsLogicReelAutomation)'s
Analytics/Lesson/Remix agents, built against our own existing YouTube Data
API + Gemini stack rather than their Claude-subscription/local-PC setup.

Simpler than their version on purpose: a "remix" here is just a positive
lesson string fed into the same prompt that already reads lessons
("stories like X did well, lean into that again"), not a separately
queued remake -- one prompt-context mechanism covers both hits and flops.

Without this module, a video's YouTube video_id was discarded the moment
set_thumbnail was done with it (see run_daily.py) -- there was no way to
look up later which script a given video came from, which evaluating
performance needs.

Uses YOUTUBE_API_KEY (a plain API key), not the per-track OAuth tokens --
videos.list(part=statistics) is a public read, and confirmed live
(2026-12-06) that our OAuth tokens (scoped to youtube.upload +
yt-analytics.readonly) get a 403 "insufficient authentication scopes"
calling it, same issue as pipeline.outlier_research's search.list.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Optional

from googleapiclient.discovery import build

from pipeline.config import ROOT_DIR, YOUTUBE_API_KEY

PUBLISHED_DIR = ROOT_DIR / "scripts_queue" / "state" / "published"
LESSONS_DIR = ROOT_DIR / "scripts_queue" / "state" / "lessons"

# A video isn't evaluated until it's had a few days to find its real
# audience -- same reasoning as the 3-day wait in the repo this was
# adapted from. HIT/FLOP multipliers are relative to this track's OWN
# running average view count, not an absolute number, since tracks differ
# wildly in scale.
EVAL_AFTER_DAYS = 3
HIT_MULTIPLIER = 3.0
FLOP_MULTIPLIER = 0.5
LESSON_HISTORY_MAX = 30


def _published_path(track_key: str) -> Path:
    return PUBLISHED_DIR / f"{track_key}.json"


def _lessons_path(track_key: str) -> Path:
    return LESSONS_DIR / f"{track_key}.json"


def _load_json_list(path: Path) -> list:
    return json.loads(path.read_text()) if path.exists() else []


def record_published_video(
    track_key: str, video_id: str, script_id: str, title: str, published_date: Optional[str] = None,
) -> None:
    """Appends one record to this track's published-video ledger. Call
    right after a successful (non-dry-run) upload."""
    path = _published_path(track_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = _load_json_list(path)
    records.append({
        "video_id": video_id,
        "script_id": script_id,
        "title": title,
        "published_date": published_date or date.today().isoformat(),
        "evaluated": False,
        "view_count": None,
    })
    path.write_text(json.dumps(records, indent=2))


def get_recent_lessons(track_key: str, limit: int = 10) -> list[str]:
    """Lessons (flops to avoid, hits to lean into), most recent first --
    meant to be folded into a story/lyrics-generation Gemini prompt as
    extra context, same pattern as manifestation's title-history."""
    lessons = _load_json_list(_lessons_path(track_key))
    return list(reversed(lessons))[:limit]


def _save_lesson(track_key: str, lesson: str) -> None:
    path = _lessons_path(track_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    lessons = _load_json_list(path)
    lessons.append(lesson)
    path.write_text(json.dumps(lessons[-LESSON_HISTORY_MAX:], indent=2))


def _fetch_view_count(youtube_service, video_id: str) -> Optional[int]:
    response = youtube_service.videos().list(part="statistics", id=video_id).execute()
    items = response.get("items", [])
    if not items:
        return None  # deleted/private/not found -- caller skips, doesn't crash
    return int(items[0]["statistics"].get("viewCount", 0))


def evaluate_pending_videos(track_key: str, today: Optional[date] = None) -> list[str]:
    """Checks every published-but-not-yet-evaluated video at least
    EVAL_AFTER_DAYS old: pulls its real view count (videos.list is 1 quota
    unit, cheap), compares against this track's own running average from
    previously evaluated videos, and writes a lesson for a clear hit or
    flop. Returns the lesson strings written this call, for logging.
    No-ops (returns []) if YOUTUBE_API_KEY isn't set yet."""
    if not YOUTUBE_API_KEY:
        return []
    today = today or date.today()
    path = _published_path(track_key)
    records = _load_json_list(path)
    if not records:
        return []

    evaluated_views = [r["view_count"] for r in records if r.get("evaluated") and r.get("view_count") is not None]
    youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

    new_lessons = []
    for record in records:
        if record.get("evaluated"):
            continue
        published = date.fromisoformat(record["published_date"])
        if (today - published).days < EVAL_AFTER_DAYS:
            continue

        view_count = _fetch_view_count(youtube, record["video_id"])
        if view_count is None:
            continue
        record["view_count"] = view_count
        record["evaluated"] = True

        baseline = sum(evaluated_views) / len(evaluated_views) if evaluated_views else None
        if baseline and baseline > 0:
            ratio = view_count / baseline
            if ratio >= HIT_MULTIPLIER:
                lesson = (f"HIT ({view_count} views, {ratio:.1f}x this track's normal): "
                          f"\"{record['title']}\" -- lean into this kind of topic/angle again.")
                _save_lesson(track_key, lesson)
                new_lessons.append(lesson)
            elif ratio <= FLOP_MULTIPLIER:
                lesson = (f"FLOP ({view_count} views, {ratio:.1f}x this track's normal): "
                          f"\"{record['title']}\" -- avoid repeating this angle.")
                _save_lesson(track_key, lesson)
                new_lessons.append(lesson)
        # feeds into the baseline for any later record evaluated in this same call
        evaluated_views.append(view_count)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2))
    return new_lessons
