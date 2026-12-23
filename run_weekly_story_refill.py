#!/usr/bin/env python3
"""Weekly orchestrator: generates a week's worth of stories per track via
the Gemini API (pipeline.story_writer) and writes them into
scripts_queue/pending/<track>/. Replaces the manual "write ~28 scripts by
hand every week" step — this is the only place in the pipeline that calls
an LLM; run_daily.py still only ever *consumes* the queue.

If GEMINI_API_KEY isn't set, this exits cleanly (not an error) so a missing
key doesn't fail CI — the queue just doesn't get refilled until it's added.
One track's generation failure doesn't block the others.
"""

from __future__ import annotations

import sys
import traceback

import json

from pipeline.config import GEMINI_API_KEY, QUEUE_PENDING_DIR, TRACKS
from pipeline.doodle_script import DoodleScriptRejected, generate_doodle_script
from pipeline.doodle_script import to_dict as doodle_to_dict
from pipeline.feedback import get_recent_lessons
from pipeline.manifestation_lyrics import GeminiUnavailable, _load_title_history, history_entry, pick_theme, write_song
from pipeline.manifestation_video import DEFAULT_CHARACTER
from pipeline.research import ResearchFailed, generate_researched_script
from pipeline.outlier_research import research_outliers
from pipeline.story_writer import generate_next_episode, generate_stories, write_stories

STORIES_PER_TRACK = 7  # one week of daily buffer per track
# How many ready-to-make videos to keep waiting, for the tracks that can also
# write one on the spot.
TOP_UP_TO = {"doodle": 7, "song": 7}


def _refill_serialized(track) -> None:
    # Each call continues from the last-saved series state, so episodes
    # must be generated one at a time, in order — not as a single batch
    # call like the standalone tracks.
    for _ in range(STORIES_PER_TRACK):
        episode = generate_next_episode(track)
        written = write_stories(track, [episode])
        for path in written:
            print(f"[{track.key}] Wrote {path} (episode {episode.episode_number})")


def _top_up(track) -> None:
    queue = QUEUE_PENDING_DIR / track.key
    queue.mkdir(parents=True, exist_ok=True)
    waiting = len(list(queue.glob("*.json")))
    print(f"[{track.key}] {waiting} waiting, topping up to {TOP_UP_TO[track.content_type]}...")
    try:
        for n in range(waiting, TOP_UP_TO[track.content_type]):
            if track.content_type == "doodle":
                write = generate_researched_script if track.researched else generate_doodle_script
                item = doodle_to_dict(write(track))
            else:
                queued = [json.loads(p.read_text()) for p in queue.glob("*.json")]
                history = _load_title_history() + [history_entry(s) for s in queued]
                item = write_song(pick_theme(n), DEFAULT_CHARACTER, history, get_recent_lessons(track.key))
            path = queue / f"{item['id']}.json"
            path.write_text(json.dumps(item, indent=2, ensure_ascii=False) + "\n")
            print(f"[{track.key}] Wrote {path}")
    except (GeminiUnavailable, DoodleScriptRejected, ResearchFailed) as e:
        # Not a failure: the daily run writes its own when the queue's empty.
        print(f"[{track.key}] Stopped topping up: {e}")


def run() -> int:
    if not GEMINI_API_KEY:
        print("GEMINI_API_KEY not set — skipping story refill.")
        return 0

    any_failed = False
    for track in TRACKS.values():
        if track.content_type in TOP_UP_TO and not track.paused:
            try:
                _top_up(track)
            except Exception:
                any_failed = True
                print(f"[{track.key}] FAILED:")
                traceback.print_exc()
            continue
        if track.content_type != "story":
            # generate_stories/write_stories only know the Script schema
            # (id/title/description/tags/scenes[...]) -- content_type=
            # "canvas" (math_explainers) needs MathScript's schema instead
            # (piece/narration_lines/params, no AI-generatable "piece"
            # picker built yet). Calling the story generator for it just
            # wrote Script-shaped JSON into its queue, which run_math_
            # track's MathScript.validate rejected outright -- confirmed in
            # production: every scheduled run from 2026-09-05 onward failed
            # on exactly this.
            print(f"[{track.key}] content_type={track.content_type!r} doesn't use the story-schema "
                  f"generator -- skipping.")
            continue
        try:
            hooks = research_outliers(track)  # no-op if track.research_query is unset
            if hooks:
                print(f"[{track.key}] Refreshed {len(hooks)} hook pattern(s) from current outlier research.")
            if track.serialized:
                print(f"[{track.key}] Generating {STORIES_PER_TRACK} more episodes...")
                _refill_serialized(track)
            else:
                print(f"[{track.key}] Generating {STORIES_PER_TRACK} stories...")
                scripts = generate_stories(track, count=STORIES_PER_TRACK)
                written = write_stories(track, scripts)
                for path in written:
                    print(f"[{track.key}] Wrote {path}")
        except Exception:
            any_failed = True
            print(f"[{track.key}] FAILED:")
            traceback.print_exc()

    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(run())
