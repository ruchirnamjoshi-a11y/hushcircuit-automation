import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

import run_daily
from pipeline import doodle_script, doodle_video, kokoro_tts
from pipeline.ai_image import CloudflareQuotaExhausted
from pipeline.config import DOODLE_FONT, DOODLE_HOST_REFERENCE, QUEUE_PENDING_DIR, TRACKS
from pipeline.doodle_script import DoodleScript, DoodleScriptError, DoodleScriptRejected, Shot
from pipeline.state import days_since_produced

TRACK = TRACKS["math_explainers"]


def _data(**overrides):
    shots = [{"narration": "This is a sentence with eight words, honestly.", "kind": "scene", "visual": "a dog"}
             for _ in range(16)]
    shots += [{"narration": "And here comes the final answer now.", "kind": "card", "text": "= 60"} for _ in range(3)]
    return {"id": "x", "title": "T", "description": "D", "tags": [], "shots": shots, **overrides}


# --- scripts ---


def test_valid_script_passes_and_round_trips():
    script = doodle_script.validate(_data())
    assert doodle_script.validate(doodle_script.to_dict(script)) == script


@pytest.mark.parametrize("bad_shot, complaint", [
    ({"narration": "It was 1793 back then.", "kind": "card", "text": "1793"}, "digits"),
    ({"narration": "A scene with nothing.", "kind": "scene"}, "no visual"),
    ({"narration": "A card that overflows.", "kind": "card", "text": "way too long to fit on a card"}, "16 characters"),
    ({"narration": "Dots.", "kind": "dots"}, "rows and cols"),
    ({"narration": "Grid.", "kind": "grid", "numbers": [1, 2], "highlights": [9]}, "highlights"),
    ({"narration": "Huh.", "kind": "movie"}, "unknown kind"),
])
def test_bad_shots_are_rejected(bad_shot, complaint):
    data = _data()
    data["shots"][-1] = bad_shot
    with pytest.raises(DoodleScriptError, match=complaint):
        doodle_script.validate(data)


def test_dot_grid_too_big_to_draw_becomes_a_number_card():
    data = _data()
    data["shots"][-1] = {"narration": "That makes a lot of layers.", "kind": "dots", "rows": 16, "cols": 8, "highlight": 128}
    shot = doodle_script.validate(data).shots[-1]
    assert (shot.kind, shot.text, shot.rows) == ("card", "16 x 8\n= 128", 0)


def test_unsupported_symbols_are_spelled_out():
    data = _data()
    data["shots"][-1]["text"] = "√9 ≈ 3"
    assert doodle_script.validate(data).shots[-1].text == "root 9 ~ 3"


def _gemini(*reviews):
    """Fake Gemini: pitches a topic, writes a valid script, reviews in turn."""
    reviews = iter(reviews)
    prompts = []

    def ask(prompt, schema, image_jpeg=None):
        prompts.append(prompt)
        if schema is doodle_script.IDEAS_SCHEMA:
            return {"ideas": [{"title": "Idea", "question": "?", "surprising_answer": "!", "second_twist": "!!"}],
                    "best_index": 7}
        if schema is doodle_script.SCRIPT_SCHEMA:
            return _data()
        return next(reviews)

    return ask, prompts


OK = {"passed": True, "issues": []}
WRONG = {"passed": False, "issues": ["six times seven is not 43"]}


def test_failed_review_is_sent_back_with_notes_then_accepted():
    ask, prompts = _gemini(WRONG, OK)
    with patch.object(doodle_script, "ask", ask), patch.object(doodle_script, "past_titles", return_value=[]):
        script = doodle_script.generate_doodle_script(TRACK)
    assert script.title == "T"
    assert "six times seven is not 43" in prompts[-2]


def test_script_that_never_passes_review_is_not_posted():
    ask, _ = _gemini(*[WRONG] * 20)
    with patch.object(doodle_script, "ask", ask), patch.object(doodle_script, "past_titles", return_value=[]):
        with pytest.raises(DoodleScriptRejected):
            doodle_script.generate_doodle_script(TRACK)


def test_unusable_queued_script_does_not_block_the_next(tmp_path):
    (tmp_path / "a.json").write_text("{broken")
    (tmp_path / "b.json").write_text(json.dumps({"id": "b"}))
    (tmp_path / "c.json").write_text(json.dumps(_data()))
    assert doodle_script.load_next_pending(tmp_path)[0].name == "c.json"


def test_every_queued_doodle_script_is_valid():
    for path in (QUEUE_PENDING_DIR / TRACK.key).glob("*.json"):
        doodle_script.validate(json.loads(path.read_text()))


# --- voice ---


def _timings(phonemes):
    return [SimpleNamespace(phoneme=p, start=i * 0.1, end=(i + 1) * 0.1) for i, p in enumerate(phonemes)]


def test_word_times_follow_the_phonemes():
    words = kokoro_tts.word_times("hi you.", _timings("hI ju."))
    assert [w for w, *_ in words] == ["hi", "you."]
    assert words[0][1:] == pytest.approx((0.0, 0.2))
    assert words[1][1:] == pytest.approx((0.3, 0.5))


def test_word_times_survive_words_run_together():
    words = kokoro_tts.word_times("on the dog", _timings("ɒnðə dɒg"))
    assert [w for w, *_ in words] == ["on", "the", "dog"]
    assert all(a[2] <= b[1] + 1e-9 for a, b in zip(words, words[1:]))


def test_bad_model_download_is_refused(tmp_path):
    response = MagicMock()
    response.__enter__.return_value.iter_content.return_value = [b"not the model"]
    with patch("pipeline.kokoro_tts.requests.get", return_value=response):
        with pytest.raises(kokoro_tts.KokoroUnavailable, match="checksum"):
            kokoro_tts.ensure_model(tmp_path)
    assert list(tmp_path.iterdir()) == []


# --- pictures ---


def _script(*shots):
    return DoodleScript("x", "T", "D", list(shots))


DOG = Shot("Look at this dog.", "scene", visual="a dog")


def _draw_shots(tmp_path, script, verdicts):
    verdicts = iter(verdicts)
    draw = MagicMock(side_effect=lambda shot, seed: Image.new("RGB", (72, 128)))
    with patch.object(doodle_video, "_draw", draw), \
         patch.object(doodle_video, "find_bad_drawings", lambda *_: next(verdicts)):
        return doodle_video.draw_shots(script, tmp_path, seed=1), draw


def test_bad_drawing_is_redrawn_with_a_new_seed(tmp_path):
    (script, paths), draw = _draw_shots(tmp_path, _script(DOG, DOG), [{1: "two heads"}, {}])
    assert set(paths) == {0, 1}
    assert draw.call_count == 3
    assert len({call.args[1] for call in draw.call_args_list}) == 3


def test_drawing_that_never_works_becomes_a_card(tmp_path):
    (script, paths), _ = _draw_shots(tmp_path, _script(DOG, DOG), [{1: "two heads"}] * 3)
    assert set(paths) == {0}
    assert script.shots[1].kind == "card"
    assert script.shots[1].text == "Look at this\ndog"


def test_quota_exhaustion_is_not_retried():
    with patch.object(doodle_video, "_call_cloudflare", side_effect=CloudflareQuotaExhausted("x")) as call:
        with pytest.raises(CloudflareQuotaExhausted):
            doodle_video._draw(DOG, 1)
    assert call.call_count == 1


def test_host_shots_use_the_reference_drawing():
    with patch.object(doodle_video, "_call_cloudflare", return_value=Image.new("RGB", (72, 128))) as call:
        doodle_video._draw(Shot("Hi.", "host", visual="waving"), 1)
        doodle_video._draw(DOG, 1)
    assert call.call_args_list[0].args[2] == DOODLE_HOST_REFERENCE.read_bytes()
    assert call.call_args_list[1].args[2] is None


@pytest.mark.parametrize("shot", [
    Shot("", "card", text="47 x 99\n= 4653"),
    Shot("", "dots", rows=7, cols=9, highlight=21),
    Shot("", "pie", slices=6, highlight=2),
    Shot("", "grid", numbers=list(range(1, 51)), highlights=[2, 3]),
    Shot("", "hand"),
])
@pytest.mark.parametrize("progress", [0.0, 0.5, 1.0])
def test_code_drawn_pictures_fill_the_frame(shot, progress):
    assert doodle_video._CODE_DRAWN[shot.kind](shot, progress).size == (1080, 1920)


def test_too_many_cards_in_a_row_are_rejected():
    data = _data()
    data["shots"] = data["shots"][4:] + [data["shots"][-1]]
    with pytest.raises(DoodleScriptError, match="in a row"):
        doodle_script.validate(data)


def test_thumbnail(tmp_path):
    Image.new("RGB", (720, 1280)).save(tmp_path / "a.png")
    out = doodle_video.make_thumbnail("Why Two Small Pizzas Are a Total Scam", tmp_path / "a.png", tmp_path / "t.jpg")
    assert Image.open(out).size == (1280, 720)


def test_font_is_bundled():
    assert DOODLE_FONT.exists() and (DOODLE_FONT.parent / "OFL.txt").exists()


# --- timing ---


def test_pictures_change_when_their_words_are_spoken():
    def speak(text, voice, speed):
        words = text.split()
        return kokoro_tts.SpokenText(np.ones(len(words) * 12000, np.float32),
                                     [(w, i * 0.5, i * 0.5 + 0.4) for i, w in enumerate(words)])

    script = _script(Shot("One two.", "scene", visual="a"), Shot("Three four,", "scene", visual="b"),
                     Shot("five six.", "card", text="6"))
    with patch.object(doodle_video, "speak", side_effect=speak) as spoken:
        narration = doodle_video.narrate(script, "am_onyx")
    assert [c.args[0] for c in spoken.call_args_list] == ["One two.", "Three four, five six."]
    assert narration.starts[0] == 0
    assert narration.starts == sorted(narration.starts)
    assert narration.starts[2] - narration.starts[1] == pytest.approx(1.0)
    assert {c.shot for c in narration.captions} == {0, 1, 2}
    assert narration.duration > 3


# --- the daily run ---


def _produce(tmp_path, hour=9, queued=None, limit_hit_after=1, dry_run=False):
    token = tmp_path / "token.json"
    token.write_text("{}")
    script = doodle_script.validate(_data())
    produced = []
    now = MagicMock()
    now.now.return_value = datetime(2026, 12, 10, hour, tzinfo=timezone.utc)
    mocks = dict(
        youtube_token_path=MagicMock(return_value=token),
        already_produced_today=lambda key, limit: len(produced) >= limit_hit_after,
        mark_produced_today=lambda key: produced.append(key),
        load_next_pending_doodle=MagicMock(return_value=queued),
        generate_doodle_script=MagicMock(return_value=script),
        make_doodle_video=MagicMock(return_value=(tmp_path / "v.mp4", tmp_path / "t.jpg")),
        upload_daily_video=MagicMock(return_value={"video": {"dry_run": dry_run, "video_id": "abc"}}),
        record_published_video=MagicMock(),
        mark_used=MagicMock(),
        QUEUE_USED_DIR=tmp_path / "used",
        OUTPUT_DIR=tmp_path / "out",
        datetime=now,
    )
    with patch.multiple("run_daily", **mocks):
        run_daily.run_doodle_track(TRACK, dry_run=dry_run)
    return mocks, produced


def test_empty_queue_writes_a_script_and_remembers_it(tmp_path):
    mocks, produced = _produce(tmp_path)
    mocks["generate_doodle_script"].assert_called_once()
    mocks["upload_daily_video"].assert_called_once()
    mocks["record_published_video"].assert_called_once_with(TRACK.key, "abc", "x", "T")
    assert json.loads((tmp_path / "used" / TRACK.key / "x.json").read_text())["title"] == "T"
    assert len(produced) == 1


def test_queued_script_goes_first(tmp_path):
    queued = (tmp_path / "q.json", doodle_script.validate(_data()))
    mocks, _ = _produce(tmp_path, queued=queued)
    mocks["generate_doodle_script"].assert_not_called()
    mocks["mark_used"].assert_called_once()


def test_one_video_per_run_until_evening_then_catches_up(tmp_path):
    assert len(_produce(tmp_path, hour=9, limit_hit_after=2)[1]) == 1
    assert len(_produce(tmp_path, hour=22, limit_hit_after=2)[1]) == 2


def test_dry_run_records_nothing(tmp_path):
    mocks, produced = _produce(tmp_path, dry_run=True)
    assert produced == []
    mocks["record_published_video"].assert_not_called()


@pytest.mark.parametrize("days, exit_code", [(0, 0), (2, 0), (3, 1), (None, 0)])
def test_a_channel_that_goes_quiet_fails_the_run(days, exit_code):
    with patch("run_daily.run_doodle_track"), patch("run_daily.days_since_produced", return_value=days):
        assert run_daily.run(track_key=TRACK.key) == exit_code


def test_days_since_produced(tmp_path):
    assert days_since_produced("t", tmp_path) is None
    (tmp_path / "t.json").write_text(json.dumps({"last_produced_date": (date.today() - timedelta(4)).isoformat()}))
    assert days_since_produced("t", tmp_path) == 4


def test_fun_by_math_uses_the_new_format():
    assert (TRACK.content_type, TRACK.voice, TRACK.videos_per_day, TRACK.must_post) == ("doodle", "am_onyx", 1, True)


def test_researched_channel_uses_the_research_writer(tmp_path):
    import dataclasses
    script = doodle_script.validate(_data())
    track = dataclasses.replace(TRACK, key="body", researched=True)
    token = tmp_path / "token.json"
    token.write_text("{}")
    researched = MagicMock(return_value=script)
    with patch.multiple(
        "run_daily", youtube_token_path=MagicMock(return_value=token), already_produced_today=MagicMock(side_effect=[False, True]),
        mark_produced_today=MagicMock(), load_next_pending_doodle=MagicMock(return_value=None),
        generate_doodle_script=MagicMock(side_effect=AssertionError("maths writer used")),
        generate_researched_script=researched,
        make_doodle_video=MagicMock(return_value=(tmp_path / "v.mp4", tmp_path / "t.jpg")),
        upload_daily_video=MagicMock(return_value={"video": {"video_id": "abc"}}), record_published_video=MagicMock(),
        QUEUE_USED_DIR=tmp_path / "used", OUTPUT_DIR=tmp_path / "out",
    ):
        run_daily.run_doodle_track(track)
    researched.assert_called_once_with(track)
