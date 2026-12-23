import dataclasses
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from pipeline.ai_image import CloudflareQuotaExhausted
from pipeline.config import TRACKS

import run_daily

TEENS_TRACK = TRACKS["teens"]  # produce_long_form=False, shares_images_with=""
# No live track uses the canvas pipeline any more; this keeps it covered.
MATH_TRACK = dataclasses.replace(TRACKS["math_explainers"], content_type="canvas")

# kids/hindi_mythology were retired from production (2026-09-15) and no
# longer exist in pipeline.config.TRACKS, but they were the only two real
# tracks with produce_long_form=True / shares_images_with set, so several
# tests below still need a track shaped like them. Built as isolated
# fixtures rather than depending on production TRACKS containing these
# specific keys — same reasoning as the paused-track fixture below.
KIDS_TRACK = dataclasses.replace(TEENS_TRACK, key="kids", produce_long_form=True)
HINDI_TRACK = dataclasses.replace(
    TEENS_TRACK, key="hindi_mythology", produce_long_form=True, shares_images_with="kids",
)


def _patch_pipeline(**overrides):
    """Common set of downstream-stage patches for a successful run_track
    pass, with sane defaults; pass overrides to replace specific ones."""
    defaults = dict(
        generate_scene_image_raw=MagicMock(return_value=(Path("/fake/img.png"), False)),
        synthesize_script_for_track=MagicMock(return_value=[MagicMock(), MagicMock()]),
        fit_scene_image=MagicMock(return_value=Path("/fake/fitted.png")),
        pick_music_track=MagicMock(return_value=None),
        assemble_short=MagicMock(return_value=Path("/fake/video.mp4")),
        assemble_long_form=MagicMock(return_value=Path("/fake/video_long.mp4")),
        generate_thumbnail=MagicMock(return_value=Path("/fake/thumb.jpg")),
        upload_daily_video=MagicMock(return_value={"video": {"video_id": "fake-video-id"}, "thumbnail": {}}),
        mark_used=MagicMock(),
        mark_produced_today=MagicMock(),
        record_published_video=MagicMock(),
    )
    defaults.update(overrides)
    return defaults


def test_run_track_skips_if_already_produced_today(tmp_path):
    with patch("run_daily.already_produced_today", return_value=True), \
         patch("run_daily.load_next_pending") as mock_load:
        result = run_daily.run_track(KIDS_TRACK, dry_run=False)

    assert result is True
    mock_load.assert_not_called()  # never even looked at the queue


def test_run_track_dry_run_ignores_already_produced_today(tmp_path):
    # dry runs are for local testing and shouldn't be blocked by real
    # production state, nor should they be able to set it
    with patch("run_daily.already_produced_today", return_value=True) as mock_check, \
         patch("run_daily.load_next_pending", return_value=None):
        result = run_daily.run_track(KIDS_TRACK, dry_run=True)

    assert result is True
    mock_check.assert_not_called()


def test_run_track_skips_if_no_youtube_token_yet(tmp_path):
    missing_token = tmp_path / "no_such_token.json"
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=missing_token), \
         patch("run_daily.load_next_pending") as mock_load:
        result = run_daily.run_track(KIDS_TRACK, dry_run=False)

    assert result is True
    mock_load.assert_not_called()  # never even looked at the queue


def test_run_track_dry_run_ignores_missing_youtube_token(tmp_path):
    missing_token = tmp_path / "no_such_token.json"
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=missing_token), \
         patch("run_daily.load_next_pending", return_value=None):
        result = run_daily.run_track(KIDS_TRACK, dry_run=True)

    assert result is True


def test_run_track_raises_quota_exhausted_from_reference_portrait_probe(tmp_path):
    fake_script = MagicMock()
    fake_script.title = "Test"
    fake_script.id = "test-id"
    fake_script.scenes = [MagicMock(), MagicMock()]
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")

    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "script.json", fake_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch("run_daily.generate_scene_image_raw", side_effect=CloudflareQuotaExhausted("exhausted")) as mock_gen, \
         patch("run_daily.synthesize_script_for_track") as mock_tts:
        try:
            run_daily.run_track(KIDS_TRACK, dry_run=False)
            assert False, "expected CloudflareQuotaExhausted to propagate"
        except CloudflareQuotaExhausted:
            pass

    # aborted before TTS ever ran — the reference-portrait probe is the very first real work
    mock_tts.assert_not_called()
    assert mock_gen.call_count == 1
    _, kwargs = mock_gen.call_args
    assert kwargs.get("raise_on_quota_exhausted") is True


def test_run_skips_remaining_tracks_after_quota_exhaustion():
    with patch("run_daily.run_track", side_effect=CloudflareQuotaExhausted("exhausted")) as mock_run_track, \
         patch("run_daily.days_since_produced", return_value=0):
        exit_code = run_daily.run(dry_run=False)

    # every track attempted exactly once before giving up (first raises,
    # the rest are skipped without calling run_track again)
    assert mock_run_track.call_count == 1
    assert exit_code == 0  # quota exhaustion is expected/handled, not a failure


def test_run_skips_paused_tracks_without_calling_run_track():
    # run() must skip a paused track before ever calling run_track/
    # run_math_track, not just before producing anything. Built from an
    # isolated fixture rather than depending on some production track in
    # pipeline.config actually being paused=True right now -- that's a
    # content decision that changes over time (all four tracks that used to
    # be paused for "not launched yet" reasons were unpaused 2026-09-05,
    # since the real blocker was a missing OAuth token, not a deliberate
    # pause), and this test's assertion shouldn't depend on it.
    import dataclasses

    paused_track = dataclasses.replace(TEENS_TRACK, key="paused-fixture", paused=True)
    active_track = dataclasses.replace(TEENS_TRACK, key="active-fixture", paused=False)
    fixture_tracks = {paused_track.key: paused_track, active_track.key: active_track}

    with patch("run_daily.TRACKS", fixture_tracks), \
         patch("run_daily.run_track", return_value=True) as mock_run_track, \
         patch("run_daily.run_math_track", return_value=True) as mock_run_math_track:
        run_daily.run(dry_run=False)

    called_keys = {c.args[0].key for c in mock_run_track.call_args_list}
    called_keys |= {c.args[0].key for c in mock_run_math_track.call_args_list}
    assert paused_track.key not in called_keys
    assert active_track.key in called_keys


def test_run_continues_past_a_real_failure_on_one_track():
    # No real production track has produce_long_form=True since kids/
    # hindi_mythology were retired (2026-09-15), so this needs its own
    # fixture set to keep covering "the failing track's long-form call is
    # skipped, but a healthy produce_long_form=True track's still runs" --
    # built in isolation rather than depending on production TRACKS shape.
    failing = dataclasses.replace(TEENS_TRACK, key="failing-fixture", produce_long_form=True)
    ok_story = dataclasses.replace(TEENS_TRACK, key="ok-story-fixture", produce_long_form=True)
    ok_short_only = dataclasses.replace(TEENS_TRACK, key="ok-short-fixture", produce_long_form=False)
    canvas_fixture = dataclasses.replace(MATH_TRACK, key="canvas-fixture")
    song_fixture = dataclasses.replace(TRACKS["manifestation"], key="song-fixture", paused=False)
    fixture_tracks = {t.key: t for t in (failing, ok_story, ok_short_only, canvas_fixture, song_fixture)}

    def fake_run_track(track, dry_run=False, privacy_status="private", produced_images=None):
        if track.key == failing.key:
            raise RuntimeError("boom")
        return True

    # run() dispatches by content_type -- "canvas" to run_math_track,
    # "song" to run_manifestation_track, everything else to run_track (plus
    # a SEPARATE run_long_form_track call for any Track.produce_long_form=
    # True track). All four need mocking here, or a real (unmocked) one
    # runs for real against whatever's actually queued/authorized/live-
    # API-reachable on this machine -- previously only "safe" because the
    # long-form queues happened to be empty (an accident of test timing,
    # not real isolation: queuing a long-form script, as this session did,
    # would have made this test hit live Cloudflare calls).
    with patch("run_daily.TRACKS", fixture_tracks), \
         patch("run_daily.run_track", side_effect=fake_run_track) as mock_run_track, \
         patch("run_daily.run_long_form_track", return_value=True) as mock_run_long_form_track, \
         patch("run_daily.run_math_track", return_value=True) as mock_run_math_track, \
         patch("run_daily.run_manifestation_track", return_value=True) as mock_run_manifestation_track:
        exit_code = run_daily.run(dry_run=False)

    # failing's run_track raises, so its run_long_form_track call is never
    # reached -- ok_story's (the other produce_long_form=True track) is.
    assert mock_run_track.call_count == 3  # failing, ok_story, ok_short_only
    assert mock_run_long_form_track.call_count == 1  # only ok_story
    assert mock_run_math_track.call_count == 1
    assert mock_run_manifestation_track.call_count == 1
    assert exit_code == 1  # a real failure does affect the exit code


def test_run_track_marks_produced_today_only_on_real_success(tmp_path):
    fake_script = MagicMock()
    fake_script.title = "Test"
    fake_script.id = "test-id"
    fake_script.scenes = [MagicMock(), MagicMock()]
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")
    fake_image_path = tmp_path / "img.png"
    fake_image_path.write_bytes(b"fake-image-bytes")

    patches = _patch_pipeline(
        generate_scene_image_raw=MagicMock(return_value=(fake_image_path, False)),
    )
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "script.json", fake_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches):
        run_daily.run_track(KIDS_TRACK, dry_run=False)

    patches["mark_produced_today"].assert_called_once_with(KIDS_TRACK.key)


def test_story_seed_is_stable_and_varies_by_id():
    assert run_daily._story_seed("the-tryout") == run_daily._story_seed("the-tryout")
    assert run_daily._story_seed("the-tryout") != run_daily._story_seed("a-different-story")


def test_run_track_passes_character_reference_and_shared_seed_to_every_call(tmp_path):
    fake_script = MagicMock()
    fake_script.title = "Test"
    fake_script.id = "test-id"
    fake_script.character_reference = "a small cream-colored rabbit"
    fake_script.scenes = [MagicMock(), MagicMock(), MagicMock()]
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")
    fake_image_path = tmp_path / "img.png"
    fake_image_path.write_bytes(b"fake-image-bytes")

    patches = _patch_pipeline(
        generate_scene_image_raw=MagicMock(return_value=(fake_image_path, False)),
        synthesize_script_for_track=MagicMock(return_value=[MagicMock(), MagicMock(), MagicMock()]),
    )
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "script.json", fake_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches):
        run_daily.run_track(KIDS_TRACK, dry_run=False)

    mock_gen = patches["generate_scene_image_raw"]
    expected_seed = run_daily._story_seed("test-id")
    # one reference-portrait call + one call per scene (3 scenes)
    assert mock_gen.call_count == 4
    for call in mock_gen.call_args_list:
        assert call.kwargs["character_reference"] == "a small cream-colored rabbit"
        assert call.kwargs["seed"] == expected_seed


def test_run_track_threads_reference_portrait_to_every_scene(tmp_path):
    fake_script = MagicMock()
    fake_script.title = "Test"
    fake_script.id = "test-id"
    fake_script.character_reference = ""
    fake_script.scenes = [MagicMock(), MagicMock(), MagicMock()]
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")
    fake_image_path = tmp_path / "img.png"
    fake_image_bytes = b"the-reference-portraits-real-image-bytes"
    fake_image_path.write_bytes(fake_image_bytes)

    patches = _patch_pipeline(
        generate_scene_image_raw=MagicMock(return_value=(fake_image_path, False)),
        synthesize_script_for_track=MagicMock(return_value=[MagicMock(), MagicMock(), MagicMock()]),
    )
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "script.json", fake_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches):
        run_daily.run_track(KIDS_TRACK, dry_run=False)

    calls = patches["generate_scene_image_raw"].call_args_list
    assert len(calls) == 4  # portrait + 3 scenes
    # the portrait call predates its own image existing, so it's not passed
    # a reference at all (not just None)
    assert calls[0].kwargs.get("reference_image_bytes") is None
    # every scene (including the first) gets the portrait's real bytes
    assert calls[1].kwargs["reference_image_bytes"] == fake_image_bytes
    assert calls[2].kwargs["reference_image_bytes"] == fake_image_bytes
    assert calls[3].kwargs["reference_image_bytes"] == fake_image_bytes


def test_run_track_omits_reference_image_when_portrait_used_fallback(tmp_path):
    fake_script = MagicMock()
    fake_script.title = "Test"
    fake_script.id = "test-id"
    fake_script.character_reference = ""
    fake_script.scenes = [MagicMock(), MagicMock()]
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")
    fake_image_path = tmp_path / "img.png"
    fake_image_path.write_bytes(b"gradient-fallback-bytes")

    # every call (portrait included) reports used_fallback=True
    patches = _patch_pipeline(
        generate_scene_image_raw=MagicMock(return_value=(fake_image_path, True)),
        synthesize_script_for_track=MagicMock(return_value=[MagicMock(), MagicMock()]),
    )
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "script.json", fake_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches):
        run_daily.run_track(KIDS_TRACK, dry_run=False)

    calls = patches["generate_scene_image_raw"].call_args_list
    assert calls[1].kwargs["reference_image_bytes"] is None
    assert calls[2].kwargs["reference_image_bytes"] is None


def test_run_track_uses_track_key_seed_for_serialized_tracks(tmp_path):
    hero_track = TRACKS["hero_saga"]
    fake_script = MagicMock()
    fake_script.title = "Episode 1"
    fake_script.id = "episode-1"  # deliberately different from track.key
    fake_script.character_reference = "a masked hero in a blue coat"
    fake_script.scenes = [MagicMock(), MagicMock()]
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")
    fake_image_path = tmp_path / "img.png"
    fake_image_path.write_bytes(b"fake-image-bytes")

    patches = _patch_pipeline(
        generate_scene_image_raw=MagicMock(return_value=(fake_image_path, False)),
    )
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "script.json", fake_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches):
        run_daily.run_track(hero_track, dry_run=False)

    expected_seed = run_daily._story_seed(hero_track.key)  # not the episode's script.id
    for call in patches["generate_scene_image_raw"].call_args_list:
        assert call.kwargs["seed"] == expected_seed


def test_run_track_reuses_sibling_images_without_calling_cloudflare(tmp_path):
    fake_script = MagicMock()
    fake_script.title = "Hindi Version"
    fake_script.id = "story-hi"
    fake_script.source_script_id = "story-en"
    fake_script.character_reference = ""
    fake_script.scenes = [MagicMock(), MagicMock()]
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")

    source_images_dir = tmp_path / "source_images_raw"
    source_images_dir.mkdir()
    produced_images = {("kids", "story-en"): (source_images_dir, [False, False])}

    patches = _patch_pipeline()
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "script.json", fake_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches):
        run_daily.run_track(HINDI_TRACK, dry_run=False, produced_images=produced_images)

    patches["generate_scene_image_raw"].assert_not_called()
    fit_calls = patches["fit_scene_image"].call_args_list
    assert fit_calls[0].args[0] == source_images_dir / "scene_00.png"
    assert fit_calls[1].args[0] == source_images_dir / "scene_01.png"


def test_run_track_falls_back_to_independent_generation_when_no_sibling_images(tmp_path):
    fake_script = MagicMock()
    fake_script.title = "Hindi Version"
    fake_script.id = "story-hi"
    fake_script.source_script_id = "story-en"
    fake_script.character_reference = ""
    fake_script.scenes = [MagicMock(), MagicMock()]
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")
    fake_image_path = tmp_path / "img.png"
    fake_image_path.write_bytes(b"fake-image-bytes")

    patches = _patch_pipeline(
        generate_scene_image_raw=MagicMock(return_value=(fake_image_path, False)),
    )
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "script.json", fake_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches):
        run_daily.run_track(HINDI_TRACK, dry_run=False, produced_images={})  # nothing to reuse

    # portrait + 2 scenes, generated independently since no sibling images exist yet
    assert patches["generate_scene_image_raw"].call_count == 3


def test_run_track_and_run_long_form_track_are_independent_pipelines(tmp_path):
    # Short and long-form are two SEPARATE productions now (own queue, own
    # script, own images) -- not one script cut two ways. run_track()
    # produces only the Short; a produce_long_form=True track additionally
    # needs a real run_long_form_track() call (see run_daily.run()'s
    # dispatch) reading from scripts_queue/pending/<track>/long/.
    short_script = MagicMock()
    short_script.title = "Short Test"
    short_script.id = "short-test-id"
    short_script.scenes = [MagicMock(), MagicMock()]
    long_script = MagicMock()
    long_script.title = "Long Test"
    long_script.id = "long-test-id"
    long_script.scenes = [MagicMock() for _ in range(5)]

    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")
    fake_image_path = tmp_path / "img.png"
    fake_image_path.write_bytes(b"fake-image-bytes")

    patches = _patch_pipeline(generate_scene_image_raw=MagicMock(return_value=(fake_image_path, False)))
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "script.json", short_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches):
        run_daily.run_track(KIDS_TRACK, dry_run=False)

    assert len(patches["assemble_short"].call_args_list) == 1
    assert len(patches["assemble_long_form"].call_args_list) == 0
    upload_calls = patches["upload_daily_video"].call_args_list
    assert len(upload_calls) == 1
    assert upload_calls[0].kwargs["is_short"] is True

    patches2 = _patch_pipeline(generate_scene_image_raw=MagicMock(return_value=(fake_image_path, False)))
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "long_script.json", long_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches2):
        run_daily.run_long_form_track(KIDS_TRACK, dry_run=False)

    assert len(patches2["assemble_short"].call_args_list) == 0
    assert len(patches2["assemble_long_form"].call_args_list) == 1
    upload_calls2 = patches2["upload_daily_video"].call_args_list
    assert len(upload_calls2) == 1
    assert upload_calls2[0].kwargs["is_short"] is False


def test_run_track_produce_long_form_false_uploads_only_short(tmp_path):
    fake_script = MagicMock()
    fake_script.title = "Test"
    fake_script.id = "test-id"
    fake_script.scenes = [MagicMock(), MagicMock()]
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")
    fake_image_path = tmp_path / "img.png"
    fake_image_path.write_bytes(b"fake-image-bytes")

    patches = _patch_pipeline(generate_scene_image_raw=MagicMock(return_value=(fake_image_path, False)))
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending", return_value=(tmp_path / "script.json", fake_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches):
        run_daily.run_track(TEENS_TRACK, dry_run=False)  # produce_long_form=False

    assert len(patches["assemble_short"].call_args_list) == 1
    upload_calls = patches["upload_daily_video"].call_args_list
    assert len(upload_calls) == 1
    assert upload_calls[0].kwargs["is_short"] is True


def _patch_math_pipeline(**overrides):
    fake_line_times = [MagicMock(end=5.0)]
    defaults = dict(
        synthesize_narration_lines=MagicMock(return_value=(Path("/fake/narration.mp3"), fake_line_times)),
        render_piece_video=MagicMock(return_value=Path("/fake/video.mp4")),
        pick_music_track=MagicMock(return_value=None),
        generate_thumbnail=MagicMock(return_value=Path("/fake/thumb.jpg")),
        upload_daily_video=MagicMock(return_value={"video": {"video_id": "fake-video-id"}, "thumbnail": {}}),
        mark_used=MagicMock(),
        mark_produced_today=MagicMock(),
        record_published_video=MagicMock(),
    )
    defaults.update(overrides)
    return defaults


def test_run_math_track_skips_if_already_produced_today():
    with patch("run_daily.already_produced_today", return_value=True), \
         patch("run_daily.load_next_pending_math") as mock_load:
        result = run_daily.run_math_track(MATH_TRACK, dry_run=False)

    assert result is True
    mock_load.assert_not_called()


def test_run_math_track_skips_if_no_youtube_token_yet(tmp_path):
    missing_token = tmp_path / "no_such_token.json"
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=missing_token), \
         patch("run_daily.load_next_pending_math") as mock_load:
        result = run_daily.run_math_track(MATH_TRACK, dry_run=False)

    assert result is True
    mock_load.assert_not_called()


def test_run_math_track_skips_cleanly_on_empty_queue(tmp_path):
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending_math", return_value=None) as mock_load:
        result = run_daily.run_math_track(MATH_TRACK, dry_run=False)

    assert result is True
    mock_load.assert_called_once()


def test_run_math_track_produces_and_uploads_real_pending_piece(tmp_path):
    fake_script = MagicMock()
    fake_script.title = "Gauss's Trick"
    fake_script.id = "gauss-trick"
    fake_script.piece = "gauss_trick"
    fake_script.narration_lines = ["line one", "line two"]
    existing_token = tmp_path / "token.json"
    existing_token.write_text("{}")

    patches = _patch_math_pipeline()
    with patch("run_daily.already_produced_today", return_value=False), \
         patch("run_daily.youtube_token_path", return_value=existing_token), \
         patch("run_daily.load_next_pending_math", return_value=(tmp_path / "script.json", fake_script)), \
         patch("run_daily.OUTPUT_DIR", tmp_path), \
         patch.multiple("run_daily", **patches):
        run_daily.run_math_track(MATH_TRACK, dry_run=False)

    patches["synthesize_narration_lines"].assert_called_once()
    call = patches["synthesize_narration_lines"].call_args
    assert call.args[0] == ["line one", "line two"]
    assert call.args[2] == MATH_TRACK.voice

    patches["render_piece_video"].assert_called_once()
    patches["pick_music_track"].assert_called_once()
    assert "music_path" in patches["render_piece_video"].call_args.kwargs

    upload_call = patches["upload_daily_video"].call_args
    assert upload_call.args[0] is fake_script
    assert upload_call.kwargs["is_short"] is True
    patches["mark_produced_today"].assert_called_once_with(MATH_TRACK.key)


def test_run_dispatches_canvas_tracks_to_run_math_track():
    def fake_run_track(*a, **k):
        raise AssertionError("run_track should not be called for a content_type='canvas' track")

    with patch("run_daily.run_track", side_effect=fake_run_track), \
         patch.dict("run_daily.TRACKS", {"math_explainers": MATH_TRACK}), \
         patch("run_daily.days_since_produced", return_value=0), \
         patch("run_daily.run_math_track", return_value=True) as mock_math:
        run_daily.run(dry_run=False, track_key="math_explainers")

    mock_math.assert_called_once()
    assert mock_math.call_args.args[0] is MATH_TRACK


def _run_song(tmp_path, queue_song):
    song = {
        "id": "s", "theme": "money", "title": "Fresh Song", "style_tags": "funk", "hook_phrase": "hook",
        "lyrics": "[verse]\nline one\nline two", "scenes": {"line one": ["a"], "line two": ["b"]},
    }
    queue = tmp_path / "pending" / "manifestation"
    queue.mkdir(parents=True)
    if queue_song:
        (queue / "s.json").write_text(json.dumps(song))
    token = tmp_path / "token.json"
    token.write_text("{}")

    def fake_reference(character, path):
        path.write_bytes(b"png")

    import pipeline.manifestation_lyrics as ml

    with patch.multiple(
        "pipeline.manifestation_video",
        synthesize_song=MagicMock(return_value=tmp_path / "song.mp3"), transcribe_song=MagicMock(return_value=[]),
        match_words_to_lines=MagicMock(return_value=[]), generate_character_reference=fake_reference,
        generate_scene_image=MagicMock(), build_line_clips=MagicMock(return_value=[]),
        assemble_video=MagicMock(return_value=tmp_path / "v.mp4"),
    ), patch("pipeline.ffmpeg_utils.probe_duration", return_value=160.0), \
         patch("pipeline.upload.upload_video", return_value={"video_id": "abc"}) as upload, \
         patch("pipeline.upload.set_thumbnail"), \
         patch.object(ml, "TITLE_HISTORY_PATH", tmp_path / "history.json"), \
         patch.object(ml, "write_song", return_value=song) as write_song, \
         patch.multiple(
             "run_daily", QUEUE_PENDING_DIR=tmp_path / "pending", QUEUE_USED_DIR=tmp_path / "used",
             OUTPUT_DIR=tmp_path / "out", youtube_token_path=MagicMock(return_value=token),
             already_produced_today=MagicMock(return_value=False), mark_produced_today=MagicMock(),
             record_published_video=MagicMock(), get_recent_lessons=MagicMock(return_value=[]),
         ):
        run_daily.run_manifestation_track(TRACKS["manifestation"], privacy_status="public")
    assert upload.call_args.args[1] == "Fresh Song"
    assert json.loads((tmp_path / "history.json").read_text()) == ["Fresh Song (hook)"]
    return write_song


def test_queued_song_is_used_then_retired(tmp_path):
    _run_song(tmp_path, queue_song=True).assert_not_called()
    assert (tmp_path / "used" / "manifestation" / "s.json").exists()
    assert not list((tmp_path / "pending" / "manifestation").glob("*.json"))


def test_empty_song_queue_writes_one_on_the_spot(tmp_path):
    _run_song(tmp_path, queue_song=False).assert_called_once()
