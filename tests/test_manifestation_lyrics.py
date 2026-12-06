from unittest.mock import patch

from pipeline.manifestation_lyrics import generate_lyrics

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
