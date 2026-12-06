import json
from unittest.mock import MagicMock, patch

import pipeline.outlier_research as orc
from pipeline.config import TRACKS

TEENS_TRACK = TRACKS["teens"]  # research_query set


def _mock_youtube(titles):
    service = MagicMock()
    service.search.return_value.list.return_value.execute.return_value = {
        "items": [{"snippet": {"title": t}} for t in titles]
    }
    return service


def test_research_outliers_noop_when_no_research_query():
    import dataclasses
    track = dataclasses.replace(TEENS_TRACK, research_query="")

    with patch.object(orc, "YOUTUBE_API_KEY", "fake-key"), patch("pipeline.outlier_research.build") as mock_build:
        hooks = orc.research_outliers(track)

    assert hooks == []
    mock_build.assert_not_called()


def test_research_outliers_noop_when_no_api_key():
    with patch.object(orc, "YOUTUBE_API_KEY", ""), patch("pipeline.outlier_research.build") as mock_build:
        hooks = orc.research_outliers(TEENS_TRACK)

    assert hooks == []
    mock_build.assert_not_called()


def test_research_outliers_searches_extracts_and_persists_hooks(tmp_path):
    hooks_dir = tmp_path / "hooks"

    with patch.object(orc, "YOUTUBE_API_KEY", "fake-key"), \
         patch.object(orc, "HOOKS_DIR", hooks_dir), \
         patch("pipeline.outlier_research.build", return_value=_mock_youtube(["Title A", "Title B"])) as mock_build, \
         patch("pipeline.outlier_research._call_gemini_raw", return_value={"hooks": ["hook 1", "hook 2"]}) as mock_gemini:
        hooks = orc.research_outliers(TEENS_TRACK)

    assert hooks == ["hook 1", "hook 2"]
    # uses a plain API key, not OAuth credentials -- search.list is a
    # generic public endpoint, not tied to any one channel
    assert mock_build.call_args.kwargs["developerKey"] == "fake-key"
    prompt = mock_gemini.call_args[0][0]
    assert "Title A" in prompt and "Title B" in prompt

    persisted = json.loads((hooks_dir / "teens.json").read_text())
    assert persisted == ["hook 1", "hook 2"]


def test_research_outliers_handles_no_search_results():
    with patch.object(orc, "YOUTUBE_API_KEY", "fake-key"), \
         patch("pipeline.outlier_research.build", return_value=_mock_youtube([])):
        hooks = orc.research_outliers(TEENS_TRACK)

    assert hooks == []


def test_get_recent_hooks_returns_empty_list_when_never_researched(tmp_path):
    with patch.object(orc, "HOOKS_DIR", tmp_path):
        assert orc.get_recent_hooks("never_researched_track") == []


def test_get_recent_hooks_reads_persisted_hooks(tmp_path):
    with patch.object(orc, "HOOKS_DIR", tmp_path):
        (tmp_path / "teens.json").write_text(json.dumps(["hook a", "hook b"]))
        assert orc.get_recent_hooks("teens") == ["hook a", "hook b"]
