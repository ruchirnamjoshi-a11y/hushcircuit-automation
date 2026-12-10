import json
from unittest.mock import MagicMock, patch

from pipeline.config import TRACKS

import run_weekly_story_refill


def test_refill_skips_non_story_content_types_without_calling_generate_stories():
    # Real production bug (caused every scheduled run to fail from
    # 2026-09-05 to 2026-09-07): this loop used to call generate_stories/
    # write_stories -- which only know the Script schema -- for EVERY
    # track, including math_explainers (content_type="canvas", needs
    # MathScript's completely different schema) and manifestation
    # (content_type="song", never reads a pre-written queue at all). That
    # wrote Script-shaped JSON into both queues; math_explainers' own
    # MathScript.validate rejected it outright on every run, and
    # manifestation silently accumulated 14 dead files it never read.
    non_story_keys = {k for k, t in TRACKS.items() if t.content_type != "story"}
    assert non_story_keys, "this test needs at least one non-story track to be meaningful"

    with patch("run_weekly_story_refill.GEMINI_API_KEY", "fake-key"), \
         patch("run_weekly_story_refill._top_up"), \
         patch("run_weekly_story_refill.research_outliers", return_value=[]), \
         patch("run_weekly_story_refill.generate_stories", return_value=[]) as mock_generate_stories, \
         patch("run_weekly_story_refill.generate_next_episode", return_value=MagicMock()), \
         patch("run_weekly_story_refill.write_stories", return_value=[]):
        run_weekly_story_refill.run()

    called_keys = {c.args[0].key for c in mock_generate_stories.call_args_list}
    assert non_story_keys.isdisjoint(called_keys)


def test_refill_refreshes_outlier_hooks_for_every_story_track():
    story_keys = {k for k, t in TRACKS.items() if t.content_type == "story"}
    assert story_keys, "this test needs at least one story track to be meaningful"

    with patch("run_weekly_story_refill.GEMINI_API_KEY", "fake-key"), \
         patch("run_weekly_story_refill._top_up"), \
         patch("run_weekly_story_refill.research_outliers", return_value=[]) as mock_research, \
         patch("run_weekly_story_refill.generate_stories", return_value=[]), \
         patch("run_weekly_story_refill.generate_next_episode", return_value=MagicMock()), \
         patch("run_weekly_story_refill.write_stories", return_value=[]):
        run_weekly_story_refill.run()

    called_keys = {c.args[0].key for c in mock_research.call_args_list}
    assert story_keys == called_keys


def test_refill_one_tracks_research_failure_does_not_block_others():
    def fake_research(track):
        if track.key == "teens":
            raise RuntimeError("search API boom")
        return []

    with patch("run_weekly_story_refill.GEMINI_API_KEY", "fake-key"), \
         patch("run_weekly_story_refill._top_up"), \
         patch("run_weekly_story_refill.research_outliers", side_effect=fake_research), \
         patch("run_weekly_story_refill.generate_stories", return_value=[]) as mock_generate_stories, \
         patch("run_weekly_story_refill.generate_next_episode", return_value=MagicMock()), \
         patch("run_weekly_story_refill.write_stories", return_value=[]):
        exit_code = run_weekly_story_refill.run()

    assert exit_code == 1  # a real failure is still surfaced
    called_keys = {c.args[0].key for c in mock_generate_stories.call_args_list}
    assert "teens" not in called_keys  # the track that failed never got to generate_stories
    assert "adults" in called_keys  # but the other tracks still did


def test_songs_are_topped_up_without_repeating_queued_ones(tmp_path):
    histories = []

    def fake_song(theme, character, history, lessons):
        histories.append(list(history))
        n = len(histories)
        return {"id": f"song-{n}", "title": f"T{n}", "hook_phrase": f"h{n}", "theme": theme}

    with patch("run_weekly_story_refill.QUEUE_PENDING_DIR", tmp_path), \
         patch("run_weekly_story_refill.write_song", side_effect=fake_song):
        run_weekly_story_refill._top_up(TRACKS["manifestation"])
        run_weekly_story_refill._top_up(TRACKS["manifestation"])  # already full: adds nothing

    files = list((tmp_path / "manifestation").glob("*.json"))
    assert len(files) == len(histories) == run_weekly_story_refill.TOP_UP_TO["song"]
    assert "T1 (h1)" in histories[1]
    assert {json.loads(f.read_text())["theme"] for f in files} == {"money", "motivation"}


def test_gemini_being_down_does_not_fail_the_top_up(tmp_path):
    with patch("run_weekly_story_refill.QUEUE_PENDING_DIR", tmp_path), \
         patch("run_weekly_story_refill.generate_doodle_script",
               side_effect=run_weekly_story_refill.GeminiUnavailable("busy")):
        run_weekly_story_refill._top_up(TRACKS["math_explainers"])
