"""Kokoro text-to-speech (open source, free, runs on the CPU -- including
GitHub's runners, no API key). Replaces edge-tts for tracks where a natural
voice matters; `am_onyx` is the voice picked for Fun By Math.

The v1.1 release of the model also returns per-phoneme timings, which is
what lets captions and cuts land exactly on the spoken word. (The original
v1.0 file has the same name but returns no timings -- hence the pinned
checksums.)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

from pipeline.config import MODELS_DIR

SAMPLE_RATE = 24000

_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download"
_FILES = {
    "kokoro-v1.0.onnx": (
        f"{_RELEASE}/model-files-v1.1/kokoro-v1.0.onnx",
        "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a",
    ),
    "voices-v1.0.bin": (
        f"{_RELEASE}/model-files-v1.1/voices-v1.0.bin",
        "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    ),
}
_PUNCTUATION = set(".,!?;:…—-\"'()")

_engine = None


class KokoroUnavailable(RuntimeError):
    """The voice model couldn't be downloaded (or failed its checksum)."""


@dataclass
class SpokenText:
    samples: np.ndarray  # mono float32 at SAMPLE_RATE, silence trimmed off both ends
    words: list[tuple[str, float, float]]  # (word, start, end), seconds into `samples`

    @property
    def duration(self) -> float:
        return len(self.samples) / SAMPLE_RATE


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(model_dir: Path = MODELS_DIR) -> dict[str, Path]:
    """Downloads the model files once (CI caches the directory between
    runs) and verifies them against pinned checksums."""
    model_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (url, sha256) in _FILES.items():
        path = model_dir / name
        if not path.exists() or _sha256(path) != sha256:
            part = path.with_suffix(path.suffix + ".part")
            for attempt in range(3):
                try:
                    with requests.get(url, stream=True, timeout=60) as response:
                        response.raise_for_status()
                        with part.open("wb") as f:
                            for chunk in response.iter_content(1 << 20):
                                f.write(chunk)
                    break
                except requests.RequestException as e:
                    if attempt == 2:
                        raise KokoroUnavailable(f"couldn't download {name}: {e}") from e
            if _sha256(part) != sha256:
                part.unlink()
                raise KokoroUnavailable(f"{name} failed its checksum after download")
            part.rename(path)
        paths[name] = path
    return paths


def _get_engine():
    global _engine
    if _engine is None:
        from kokoro_onnx import Kokoro  # heavy import (onnxruntime), so only when speaking

        paths = ensure_model()
        _engine = Kokoro(str(paths["kokoro-v1.0.onnx"]), str(paths["voices-v1.0.bin"]))
    return _engine


def word_times(text: str, timings) -> list[tuple[str, float, float]]:
    """Groups per-phoneme timings into per-word ones. The phonemizer
    sometimes runs two words together ("on the" -> one group); when the
    counts disagree, the spoken span is shared out by word length instead,
    which is close enough for captions within a single sentence."""
    groups: list[list[float]] = []
    current: list[float] | None = None
    for t in timings:
        if t.phoneme == " ":
            if current:
                groups.append(current)
            current = None
        elif t.phoneme not in _PUNCTUATION:
            current = [current[0] if current else t.start, t.end]
    if current:
        groups.append(current)
    words = text.split()
    if not groups or not words:
        return []
    if len(groups) != len(words):
        start, end = groups[0][0], groups[-1][1]
        total = sum(len(w) for w in words)
        position, groups = 0, []
        for w in words:
            a = start + (end - start) * position / total
            position += len(w)
            groups.append([a, start + (end - start) * position / total])
    return [(w, g[0], g[1]) for w, g in zip(words, groups)]


def speak(text: str, voice: str, speed: float = 1.0) -> SpokenText:
    samples, sample_rate, timings = _get_engine().create_timed(text, voice, speed=speed)
    assert sample_rate == SAMPLE_RATE
    words = word_times(text, timings)
    if not words:
        raise RuntimeError(f"Kokoro returned no word timings for {text!r}")
    start = max(0.0, words[0][1] - 0.04)
    end = min(len(samples) / SAMPLE_RATE, words[-1][2] + 0.10)
    clip = np.asarray(samples[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)], dtype=np.float32).copy()
    fade = int(0.015 * SAMPLE_RATE)
    clip[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
    clip[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return SpokenText(clip, [(w, a - start, b - start) for w, a, b in words])
