import json
from unittest.mock import MagicMock, patch

import pytest
import requests

import pipeline.manifestation_lyrics as ml
import pipeline.story_writer as sw
from pipeline.config import QUEUE_PENDING_DIR
from pipeline.manifestation_lyrics import (
    SONG_KEYS,
    extract_lyric_lines,
    generate_lyrics,
    is_repeat,
    load_next_pending_song,
    write_song,
)

FAKE_RESULT = {"title": "T", "style_tags": "pop", "lyrics": "la la la", "hook_phrase": "la la la"}


def test_generate_lyrics_omits_lessons_block_when_none_given():
    captured = {}

    def fake_call(prompt, schema):
        captured["prompt"] = prompt
        return FAKE_RESULT

    with patch("pipeline.manifestation_lyrics._call_gemini", side_effect=fake_call):
        generate_lyrics("money")

    assert "LESSONS FROM PAST PERFORMANCE" not in captured["prompt"]


def test_generate_lyrics_includes_lessons_block_when_given():
    captured = {}

    def fake_call(prompt, schema):
        captured["prompt"] = prompt
        return FAKE_RESULT

    with patch("pipeline.manifestation_lyrics._call_gemini", side_effect=fake_call):
        generate_lyrics("money", lessons=["FLOP: generic hooks don't land, be specific"])

    assert "LESSONS FROM PAST PERFORMANCE" in captured["prompt"]
    assert "FLOP: generic hooks don't land, be specific" in captured["prompt"]


HISTORY = ["Coins Of Joy | Daily Manifestation Song (Coins of joy)"]


def test_repeats_are_spotted():
    assert is_repeat({"title": "Coins of Joy", "hook_phrase": "new"}, HISTORY)
    assert is_repeat({"title": "New", "hook_phrase": "Coins of joy!"}, HISTORY)
    assert not is_repeat({"title": "New", "hook_phrase": "new"}, HISTORY)


def test_a_repeated_song_is_written_again():
    lyrics = "[verse]\n" + "\n".join(f"line {i}" for i in range(16))
    songs = [{"title": t, "style_tags": "pop", "lyrics": lyrics, "hook_phrase": t} for t in ("Coins Of Joy", "Fresh")]
    with patch("pipeline.manifestation_lyrics.generate_lyrics", side_effect=songs), \
         patch("pipeline.manifestation_lyrics.generate_line_scenes", return_value={"line 0": ["s"]}):
        song = write_song("money", "her", HISTORY)
    assert song["title"] == "Fresh" and song["id"].endswith("-fresh") and song["theme"] == "money"


def test_unusable_queued_song_does_not_block_the_next(tmp_path):
    (tmp_path / "a.json").write_text("{broken")
    (tmp_path / "b.json").write_text(json.dumps({"title": "half a song"}))
    (tmp_path / "c.json").write_text(json.dumps({k: "x" for k in SONG_KEYS}))
    assert load_next_pending_song(tmp_path)[0].name == "c.json"
    assert load_next_pending_song(tmp_path / "empty") is None


def test_every_queued_song_is_usable():
    for path in (QUEUE_PENDING_DIR / "manifestation").glob("*.json"):
        song = json.loads(path.read_text())
        assert all(song.get(k) for k in SONG_KEYS), path.name
        pictured = {line.lower() for line in song["scenes"]}
        assert all(line.lower() in pictured for line in extract_lyric_lines(song["lyrics"])), path.name


@pytest.mark.parametrize("call", [lambda: ml._call_gemini("p", {}), lambda: sw._call_gemini_raw("p", {})])
def test_a_dropped_connection_is_retried(call):
    good = MagicMock(status_code=200)
    good.json.return_value = {"candidates": [{"content": {"parts": [{"text": '{"ok": 1}'}]}}]}
    dropped = requests.exceptions.ConnectionError("Remote end closed connection")
    with patch("requests.post", side_effect=[dropped, good]), patch("time.sleep"), \
         patch.object(ml, "GEMINI_API_KEY", "k"), patch.object(sw, "GEMINI_API_KEY", "k"):
        assert call() == {"ok": 1}
    with patch("requests.post", side_effect=dropped), patch("time.sleep"), \
         patch.object(ml, "GEMINI_API_KEY", "k"), patch.object(sw, "GEMINI_API_KEY", "k"):
        with pytest.raises(ml.GeminiUnavailable):
            call()
