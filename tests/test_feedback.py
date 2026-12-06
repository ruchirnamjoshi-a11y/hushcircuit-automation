import json
from datetime import date
from unittest.mock import MagicMock, patch

import pipeline.feedback as fb


def _mock_youtube(view_counts: dict):
    """view_counts: {video_id: view_count or None (not found)}"""
    service = MagicMock()

    def fake_list(part, id):
        if view_counts.get(id) is None:
            service.videos.return_value.list.return_value.execute.return_value = {"items": []}
        else:
            service.videos.return_value.list.return_value.execute.return_value = {
                "items": [{"statistics": {"viewCount": str(view_counts[id])}}]
            }
        return service.videos.return_value.list.return_value

    service.videos.return_value.list.side_effect = fake_list
    return service


def test_record_published_video_appends_and_creates_dir(tmp_path):
    with patch.object(fb, "PUBLISHED_DIR", tmp_path):
        fb.record_published_video("teens", "vid1", "script1", "Title One", published_date="2026-12-01")
        fb.record_published_video("teens", "vid2", "script2", "Title Two", published_date="2026-12-02")

    records = json.loads((tmp_path / "teens.json").read_text())
    assert len(records) == 2
    assert records[0]["video_id"] == "vid1"
    assert records[0]["evaluated"] is False
    assert records[1]["title"] == "Title Two"


def test_get_recent_lessons_returns_most_recent_first_and_respects_limit(tmp_path):
    with patch.object(fb, "LESSONS_DIR", tmp_path):
        for i in range(5):
            fb._save_lesson("teens", f"lesson {i}")

        lessons = fb.get_recent_lessons("teens", limit=2)

    assert lessons == ["lesson 4", "lesson 3"]


def test_evaluate_pending_videos_noop_when_no_api_key(tmp_path):
    with patch.object(fb, "PUBLISHED_DIR", tmp_path), patch.object(fb, "YOUTUBE_API_KEY", ""), \
         patch("pipeline.feedback.build") as mock_build:
        fb.record_published_video("teens", "vid1", "s1", "Title", published_date="2026-11-20")
        lessons = fb.evaluate_pending_videos("teens", today=date(2026, 12, 6))

    assert lessons == []
    mock_build.assert_not_called()


def test_evaluate_pending_videos_skips_too_recent_records(tmp_path):
    with patch.object(fb, "PUBLISHED_DIR", tmp_path), patch.object(fb, "LESSONS_DIR", tmp_path), \
         patch.object(fb, "YOUTUBE_API_KEY", "fake-key"):
        fb.record_published_video("teens", "vid1", "s1", "Title", published_date="2026-12-05")

        with patch("pipeline.feedback.build", return_value=_mock_youtube({"vid1": 1000})) as mock_build:
            lessons = fb.evaluate_pending_videos("teens", today=date(2026, 12, 6))

    assert lessons == []
    # plain API key, not OAuth credentials -- videos.list is a public read
    assert mock_build.call_args.kwargs["developerKey"] == "fake-key"
    records = json.loads((tmp_path / "teens.json").read_text())
    assert records[0]["evaluated"] is False


def test_evaluate_pending_videos_writes_flop_lesson(tmp_path):
    with patch.object(fb, "PUBLISHED_DIR", tmp_path), patch.object(fb, "LESSONS_DIR", tmp_path), \
         patch.object(fb, "YOUTUBE_API_KEY", "fake-key"):
        fb.record_published_video("teens", "vid1", "s1", "Normal Video", published_date="2026-11-20")
        fb.record_published_video("teens", "vid2", "s2", "Flop Video", published_date="2026-12-03")

        with patch("pipeline.feedback.build", return_value=_mock_youtube({"vid1": 1000, "vid2": 100})):
            # first run: only vid1 is old enough yet, establishes the baseline, no lesson
            first_lessons = fb.evaluate_pending_videos("teens", today=date(2026, 11, 24))
            # second run, days later: vid2 is now old enough too, evaluated against that baseline
            lessons = fb.evaluate_pending_videos("teens", today=date(2026, 12, 6))

    assert first_lessons == []
    assert len(lessons) == 1
    assert "FLOP" in lessons[0]
    assert "Flop Video" in lessons[0]


def test_evaluate_pending_videos_writes_hit_lesson(tmp_path):
    with patch.object(fb, "PUBLISHED_DIR", tmp_path), patch.object(fb, "LESSONS_DIR", tmp_path), \
         patch.object(fb, "YOUTUBE_API_KEY", "fake-key"):
        fb.record_published_video("teens", "vid1", "s1", "Normal Video", published_date="2026-11-20")
        fb.record_published_video("teens", "vid2", "s2", "Hit Video", published_date="2026-12-03")

        with patch("pipeline.feedback.build", return_value=_mock_youtube({"vid1": 1000, "vid2": 5000})):
            fb.evaluate_pending_videos("teens", today=date(2026, 11, 24))
            lessons = fb.evaluate_pending_videos("teens", today=date(2026, 12, 6))

    assert len(lessons) == 1
    assert "HIT" in lessons[0]
    assert "Hit Video" in lessons[0]


def test_evaluate_pending_videos_neutral_performance_writes_no_lesson(tmp_path):
    with patch.object(fb, "PUBLISHED_DIR", tmp_path), patch.object(fb, "LESSONS_DIR", tmp_path), \
         patch.object(fb, "YOUTUBE_API_KEY", "fake-key"):
        fb.record_published_video("teens", "vid1", "s1", "Normal Video", published_date="2026-11-20")
        fb.record_published_video("teens", "vid2", "s2", "Also Normal Video", published_date="2026-12-01")

        with patch("pipeline.feedback.build", return_value=_mock_youtube({"vid1": 1000, "vid2": 1200})):
            fb.evaluate_pending_videos("teens", today=date(2026, 12, 6))
            lessons = fb.evaluate_pending_videos("teens", today=date(2026, 12, 6))

    assert lessons == []


def test_evaluate_pending_videos_skips_missing_video_without_crashing(tmp_path):
    with patch.object(fb, "PUBLISHED_DIR", tmp_path), patch.object(fb, "LESSONS_DIR", tmp_path), \
         patch.object(fb, "YOUTUBE_API_KEY", "fake-key"):
        fb.record_published_video("teens", "deleted_vid", "s1", "Gone Video", published_date="2026-11-20")

        with patch("pipeline.feedback.build", return_value=_mock_youtube({"deleted_vid": None})):
            lessons = fb.evaluate_pending_videos("teens", today=date(2026, 12, 6))

    assert lessons == []
    records = json.loads((tmp_path / "teens.json").read_text())
    assert records[0]["evaluated"] is False  # left pending, not silently marked done


def test_evaluate_pending_videos_handles_missing_ledger_file(tmp_path):
    with patch.object(fb, "PUBLISHED_DIR", tmp_path), patch.object(fb, "LESSONS_DIR", tmp_path), \
         patch.object(fb, "YOUTUBE_API_KEY", "fake-key"):
        lessons = fb.evaluate_pending_videos("never_published_track")
    assert lessons == []
