"""Turns a DoodleScript into a finished vertical Short: a new drawing every
couple of seconds, cut exactly on the spoken line.

- "host"/"scene" shots are AI drawings (Cloudflare). Every one is then
  looked at by Gemini; bad ones are redrawn, and anything still bad is
  swapped for a plain card rather than shipped.
- "card"/"dots"/"pie"/"grid"/"hand" shots are drawn here in code, because
  image models can't count -- a maths channel can't show the wrong number.
"""

from __future__ import annotations

import io
import math
import subprocess
import time
import wave
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pipeline.ai_image import CloudflareQuotaExhausted, CloudflareUnavailable, _call_cloudflare
from pipeline.config import DOODLE_FONT, DOODLE_HOST_REFERENCE, SHORT_RESOLUTION, THUMBNAIL_RESOLUTION
from pipeline.doodle_script import DRAWN_KINDS, DoodleScript, Shot, ask
from pipeline.kokoro_tts import SAMPLE_RATE, speak

W, H = SHORT_RESOLUTION
FPS = 30
SPEED = 1.08  # a touch quicker than Kokoro's default; matches the ~170wpm of the videos this is modelled on
YELLOW = "#ffd23f"

HOST = (
    "a simple stick figure with a plain round white head, messy bright blue hair, big round black glasses, "
    "a thin black line body, thin black line arms and legs"
)
STYLE = (
    "Simple hand-drawn 2D cartoon doodle, uneven thick black marker outlines, flat muted colors, no shading, "
    "no gradients, childlike webcomic style, people are stick figures with plain round white heads, vertical "
    "composition filling the whole frame with no border, subject centered. "
    "Absolutely no text, no letters, no numbers, no words anywhere. "
)

# --- pictures -------------------------------------------------------------


def shot_prompt(shot: Shot) -> str:
    if shot.kind == "host":
        return f"{STYLE}Scene: {HOST}, alone on a plain pure white background, full body: {shot.visual}"
    return f"{STYLE}Colorful, with a fully drawn background setting. Scene: {shot.visual}"


def _draw(shot: Shot, seed: int, retries: int = 3) -> Image.Image:
    reference = DOODLE_HOST_REFERENCE.read_bytes() if shot.kind == "host" else None
    for attempt in range(retries + 1):
        try:
            return _call_cloudflare(shot_prompt(shot), seed, reference).convert("RGB")
        except CloudflareQuotaExhausted:
            raise
        except Exception as e:
            print(f"[doodle] drawing failed (attempt {attempt + 1}): {str(e)[:120]}")
            if attempt < retries:
                time.sleep(5 * (attempt + 1))
    raise CloudflareUnavailable(f"couldn't draw: {shot.visual[:80]}")


REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "bad": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"number": {"type": "integer"}, "reason": {"type": "string"}},
                "required": ["number", "reason"],
            },
        }
    },
    "required": ["bad"],
}


def _contact_sheet(images: dict[int, Image.Image]) -> bytes:
    cols, w, h = 5, 300, 533
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * w, rows * (h + 44)), "#333")
    d = ImageDraw.Draw(sheet)
    for n, (index, image) in enumerate(sorted(images.items())):
        x, y = n % cols * w, n // cols * (h + 44)
        d.text((x + 10, y + 4), f"#{index + 1}", font=_font(32), fill="#7CFC00")
        sheet.paste(image.resize((w - 6, h)), (x, y + 44))
    buffer = io.BytesIO()
    sheet.save(buffer, "JPEG", quality=88)
    return buffer.getvalue()


def find_bad_drawings(script: DoodleScript, images: dict[int, Image.Image]) -> dict[int, str]:
    """Shows Gemini every drawing at once and asks which aren't usable.
    Returns {shot index: reason}."""
    wanted = "\n".join(
        f"#{i + 1}: while the narrator says \"{script.shots[i].narration}\" -- {script.shots[i].visual}"
        for i in sorted(images)
    )
    prompt = (
        "These are the drawings for a stick-figure cartoon, each labelled with its number above it. What each "
        f"one should show:\n{wanted}\n\n"
        "The style is deliberately crude, so simple or wonky is fine. The blue-haired character is our host. "
        "List as bad ONLY drawings a viewer would notice are wrong: any visible letters, words or digits; a "
        "body with extra or missing limbs or heads; the main thing it should show is missing or is the wrong "
        "thing; it shows something unrelated that wouldn't help a viewer understand the line; it's a photo or "
        "realistic instead of a cartoon; it's badly garbled; or it's inappropriate."
    )
    result = ask(prompt, REVIEW_SCHEMA, _contact_sheet(images))
    return {b["number"] - 1: b["reason"] for b in result["bad"] if b["number"] - 1 in images}


def _card_for(shot: Shot) -> Shot:
    """The stand-in for a drawing that never came out right: its own line,
    written on a card."""
    words, lines = shot.narration.rstrip(".,!?:").split(), []
    for word in words:
        if lines and len(lines[-1]) + 1 + len(word) <= 14:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return replace(shot, kind="card", text="\n".join(lines[:4]))


def draw_shots(script: DoodleScript, out_dir: Path, seed: int, redraws: int = 2) -> tuple[DoodleScript, dict[int, Path]]:
    """Returns (script, {shot index: drawing}). The script comes back
    changed if any drawing had to be replaced by a card."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drawn = [i for i, s in enumerate(script.shots) if s.kind in DRAWN_KINDS]
    images: dict[int, Image.Image] = {}
    for n, i in enumerate(drawn):
        images[i] = _draw(script.shots[i], seed + i)
        print(f"[doodle]   drawing {n + 1}/{len(drawn)} done")
    to_check = dict(images)
    for round_number in range(redraws + 1):
        bad = find_bad_drawings(script, to_check)
        if not bad:
            break
        for i, reason in bad.items():
            print(f"[doodle]   drawing for shot {i + 1} isn't right: {reason}")
        if round_number == redraws:
            print(f"[doodle]   replacing {len(bad)} drawing(s) with cards")
            shots = [_card_for(s) if i in bad else s for i, s in enumerate(script.shots)]
            script = replace(script, shots=shots)
            for i in bad:
                del images[i]
        else:
            to_check = {}
            for i in bad:
                images[i] = to_check[i] = _draw(script.shots[i], seed + i + 1000 * (round_number + 1))
    paths = {}
    for i, image in images.items():
        paths[i] = out_dir / f"shot_{i:02d}.png"
        image.save(paths[i])
    return script, paths


# --- drawing in code ------------------------------------------------------


@lru_cache(maxsize=64)
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(DOODLE_FONT), size)


def _blank() -> Image.Image:
    return Image.new("RGB", (W, H), "#fdfdfd")


def _outlined(d: ImageDraw.ImageDraw, xy, text: str, font, stroke: int, fill="white") -> None:
    d.text(xy, text, font=font, fill=fill, stroke_width=stroke, stroke_fill="black", anchor="mm")


def _card(shot: Shot, progress: float) -> Image.Image:
    image, lines = _blank(), shot.text.split("\n")
    d = ImageDraw.Draw(image)
    size = 400 if len(lines) == 1 else 250
    while max(d.textlength(x, font=_font(size)) for x in lines) > W - 140 and size > 60:
        size -= 6
    step = size * 1.35
    top = H * 0.43 - step * (len(lines) - 1) / 2
    shown = max(1, min(len(lines), int(progress / 0.75 * len(lines)) + 1))  # all up by three-quarters through
    for n, line in enumerate(lines[:shown]):
        last = len(lines) > 1 and n == len(lines) - 1
        _outlined(d, (W / 2, top + n * step), line, _font(size), max(9, size // 26), YELLOW if last else "white")
    return image


def _dots(shot: Shot, progress: float) -> Image.Image:
    image = _blank()
    d = ImageDraw.Draw(image)
    gap = min((W - 160) / shot.cols, (H * 0.56) / shot.rows, 190)
    r = gap * 0.38
    left, top = W / 2 - gap * (shot.cols - 1) / 2, H * 0.42 - gap * (shot.rows - 1) / 2
    total = shot.rows * shot.cols
    shown = min(total, int(progress / 0.6 * total) + 1)
    for n in range(shown):
        x, y = left + n % shot.cols * gap, top + n // shot.cols * gap
        d.ellipse([x - r, y - r, x + r, y + r], fill=YELLOW if n < shot.highlight else "white",
                  outline="black", width=max(5, int(r * 0.14)))
    return image


def _pie(shot: Shot, progress: float) -> Image.Image:
    s = 2  # drawn double-size and shrunk, so the slanted lines are smooth
    image = _blank().resize((W * s, H * s))
    d = ImageDraw.Draw(image)
    cx, cy, r = W * s / 2, H * s * 0.42, 400 * s
    box = [cx - r, cy - r, cx + r, cy + r]
    d.ellipse(box, fill="white", outline="black", width=16 * s)
    shown = min(shot.highlight, int(progress / 0.6 * (shot.highlight + 1)))
    step = 360 / shot.slices
    for n in range(shown):
        d.pieslice(box, -90 + n * step, -90 + (n + 1) * step, fill=YELLOW, outline="black", width=12 * s)
    for n in range(shot.slices):
        a = math.radians(-90 + n * step)
        d.line([(cx, cy), (cx + r * math.cos(a), cy + r * math.sin(a))], fill="black", width=12 * s)
    d.ellipse(box, outline="black", width=16 * s)
    return image.resize((W, H), Image.LANCZOS)


def _grid(shot: Shot, progress: float) -> Image.Image:
    image = _blank()
    d = ImageDraw.Draw(image)
    n = len(shot.numbers)
    cols = n if n <= 3 else (4 if n <= 12 else 5 if n <= 30 else 6)
    rows = math.ceil(n / cols)
    cell = min((W - 120) / cols, H * 0.6 / rows, 300)
    longest = max(len(str(x)) for x in shot.numbers)
    size = int(cell * (0.5 if longest <= 2 else 0.36 if longest == 3 else 0.28))
    left, top = W / 2 - cell * (cols - 1) / 2, H * 0.42 - cell * (rows - 1) / 2
    lit = shot.highlights[:int(progress / 0.65 * (len(shot.highlights) + 1))]
    for k, number in enumerate(shot.numbers):
        x, y, r = left + k % cols * cell, top + k // cols * cell, cell * 0.43
        d.rounded_rectangle([x - r, y - r, x + r, y + r], r * 0.4, fill=YELLOW if number in lit else "white",
                            outline="black", width=max(5, int(cell * 0.04)))
        d.text((x, y), str(number), font=_font(size), fill="black", anchor="mm")
    return image


_HAND_X, _HAND_TOP = (300, 450, 600, 750), (560, 470, 500, 620)


@lru_cache(maxsize=1)
def _hand_base() -> Image.Image:
    s, skin = 2, "#f3c9a5"
    image = _blank().resize((W * s, H * s))
    d = ImageDraw.Draw(image)

    def blob(x0, y0, x1, y1, r):
        d.rounded_rectangle([x0 * s, y0 * s, x1 * s, y1 * s], r * s, fill=skin, outline="black", width=14 * s)

    thumb = [(760 * s, 1290 * s), (935 * s, 1010 * s)]
    d.line(thumb, fill="black", width=140 * s)
    d.ellipse([865 * s, 940 * s, 1005 * s, 1080 * s], fill="black")
    for x, top in zip(_HAND_X, _HAND_TOP):
        blob(x - 62, top, x + 62, 1240, 62)
    blob(235, 1030, 815, 1480, 110)
    d.rectangle([252 * s, 1032 * s, 798 * s, 1120 * s], fill=skin)
    for x in (375, 525, 675):
        d.line([(x * s, 1000 * s), (x * s, 1085 * s)], fill="black", width=12 * s)
    d.line(thumb, fill=skin, width=112 * s)
    d.ellipse([879 * s, 954 * s, 991 * s, 1066 * s], fill=skin)
    d.ellipse([690 * s, 1220 * s, 820 * s, 1350 * s], fill=skin)
    for x, top in zip(_HAND_X, _HAND_TOP):
        for q in (1, 2, 3):
            y = (top + (1060 - top) / 3 * q) * s
            d.line([((x - 38) * s, y), ((x + 38) * s, y)], fill="#8a5a3a", width=7 * s)
    return image.resize((W, H), Image.LANCZOS)


def _hand(shot: Shot, progress: float) -> Image.Image:
    """An open hand counting 1-12 on the finger joints."""
    image = _hand_base().copy()
    d = ImageDraw.Draw(image)
    count = min(12, int(progress * 1.12 * 13))
    for n in range(count):
        x, top = _HAND_X[n // 3], _HAND_TOP[n // 3]
        y = top + (1060 - top) / 3 * (n % 3 + 0.5) + 6
        newest = n == count - 1
        r = 52 if newest else 44
        d.ellipse([x - r, y - r, x + r, y + r], fill=YELLOW if newest else "white", outline="black", width=7)
        d.text((x, y), str(n + 1), font=_font(58 if newest else 48), fill="black", anchor="mm")
    return image


_CODE_DRAWN: dict[str, Callable[[Shot, float], Image.Image]] = {
    "card": _card, "dots": _dots, "pie": _pie, "grid": _grid, "hand": _hand,
}


def _load_drawing(path: Path) -> Image.Image:
    """Fills the frame, trimming the edge where the model sometimes draws a
    rounded border."""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    trim = 0.03
    image = image.crop((int(w * trim), int(h * trim), int(w * (1 - trim)), int(h * (1 - trim))))
    return image.resize((W, H), Image.LANCZOS)


# --- sound ----------------------------------------------------------------


@dataclass
class Caption:
    shot: int
    text: str
    start: float


@dataclass
class Narration:
    samples: np.ndarray
    starts: list[float]  # when each shot's picture comes up
    captions: list[Caption]

    @property
    def duration(self) -> float:
        return len(self.samples) / SAMPLE_RATE


def _sentences(shots: list[Shot]) -> list[list[int]]:
    """Groups consecutive shots into whole sentences, so a sentence split
    over two pictures is still spoken in one breath."""
    groups, current = [], []
    for i, shot in enumerate(shots):
        current.append(i)
        if shot.narration.rstrip()[-1:] in ".?!…\"" or len(current) == 3:
            groups.append(current)
            current = []
    return groups + ([current] if current else [])


def _caption_chunks(words: list[str]) -> list[tuple[int, int]]:
    """Word ranges to show at once: up to 3 words / ~14 letters, breaking at
    punctuation."""
    chunks, start = [], 0
    for i, word in enumerate(words):
        chunk = words[start:i + 1]
        if len(chunk) == 3 or word[-1] in ".,:;?!" or len(" ".join(chunk)) >= 12 or i == len(words) - 1:
            chunks.append((start, i + 1))
            start = i + 1
    return chunks


def narrate(script: DoodleScript, voice: str) -> Narration:
    parts = [np.zeros(int(0.12 * SAMPLE_RATE), np.float32)]
    t = len(parts[0]) / SAMPLE_RATE
    starts, captions = [0.0] * len(script.shots), []
    for group in _sentences(script.shots):
        spoken = speak(" ".join(script.shots[i].narration for i in group), voice, speed=SPEED)
        n = 0
        for i in group:
            words = script.shots[i].narration.split()
            starts[i] = max(0.0, t + spoken.words[n][1] - 0.03)
            for a, b in _caption_chunks(words):
                captions.append(Caption(i, " ".join(words[a:b]), t + spoken.words[n + a][1] - 0.04))
            n += len(words)
        is_question = script.shots[group[-1]].narration.rstrip().endswith("?")
        parts += [spoken.samples, np.zeros(int((0.30 if is_question else 0.16) * SAMPLE_RATE), np.float32)]
        t += sum(len(p) for p in parts[-2:]) / SAMPLE_RATE
    parts.append(np.zeros(int(0.35 * SAMPLE_RATE), np.float32))
    samples = np.concatenate(parts)
    samples = samples / max(1e-6, float(np.abs(samples).max())) * 0.85
    starts[0] = 0.0
    for shot, start in zip(script.shots, starts):  # a soft marker "tick" as each card lands
        if shot.kind == "card":
            x = np.arange(int(0.09 * SAMPLE_RATE)) / SAMPLE_RATE
            tick = (np.sin(2 * np.pi * (520 * x - 1500 * x * x)) * np.exp(-55 * x) * 0.16).astype(np.float32)
            at = int(start * SAMPLE_RATE)
            samples[at:at + len(tick)] += tick[:len(samples) - at]
    return Narration(samples, starts, captions)


def _write_wav(samples: np.ndarray, path: Path) -> None:
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


# --- putting it together --------------------------------------------------


def _zoomed(image: Image.Image, zoom: float) -> Image.Image:
    if zoom <= 1.0005:
        return image.copy()
    cy = H * 0.44
    return image.transform(
        (W, H), Image.AFFINE,
        (1 / zoom, 0, W / 2 * (1 - 1 / zoom), 0, 1 / zoom, cy * (1 - 1 / zoom)), Image.BILINEAR,
    )


@lru_cache(maxsize=256)
def _caption_overlay(text: str) -> Image.Image:
    overlay = Image.new("RGBA", (W, 240), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    size = 112
    while d.textlength(text, font=_font(size)) > W - 100 and size > 50:
        size -= 6
    _outlined(d, (W / 2, 120), text, _font(size), 15)
    return overlay


def render(script: DoodleScript, drawings: dict[int, Path], narration: Narration, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav = out_path.with_suffix(".wav")
    _write_wav(narration.samples, wav)
    base = {i: _load_drawing(p) for i, p in drawings.items()}
    ends = narration.starts[1:] + [narration.duration]
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(wav),
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,volume=2.6dB,alimiter=limit=0.84:level=false", "-ar", "48000",
        "-c:v", "libx264", "-crf", "19", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(out_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    shot = 0
    for frame in range(int(narration.duration * FPS)):
        t = frame / FPS
        while shot + 1 < len(ends) and narration.starts[shot + 1] <= t:
            shot += 1
        elapsed = t - narration.starts[shot]
        progress = min(1.0, elapsed / max(0.01, ends[shot] - narration.starts[shot]))
        kind = script.shots[shot].kind
        if shot in base:
            image = _zoomed(base[shot], 1 + 0.035 * progress)  # slow push in
        else:
            image = _CODE_DRAWN[kind](script.shots[shot], progress)
            image = _zoomed(image, 1 + 0.05 * max(0.0, 1 - elapsed / 0.12))  # little pop
        if kind != "card":  # a card already is its own caption
            current = [c for c in narration.captions if c.shot == shot and c.start <= t]
            if current:
                overlay = _caption_overlay(current[-1].text.rstrip(".,:;"))
                image.paste(overlay, (0, int(H * 0.79) - 120), overlay)
        process.stdin.write(image.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed to encode the doodle video")
    return out_path


def make_thumbnail(title: str, drawing: Path, out_path: Path) -> Path:
    """The title beside a whole (uncropped) drawing."""
    w, h = THUMBNAIL_RESOLUTION
    art = Image.open(drawing).convert("RGB")
    art = art.resize((round(h * art.width / art.height), h), Image.LANCZOS)
    image = Image.new("RGB", (w, h), YELLOW)
    d = ImageDraw.Draw(image)
    image.paste(art, (w - art.width, 0))
    d.line([(w - art.width, 0), (w - art.width, h)], fill="black", width=10)
    room, size = w - art.width - 80, 150
    while True:
        lines = []
        for word in title.split():
            if lines and d.textlength(f"{lines[-1]} {word}", font=_font(size)) <= room:
                lines[-1] += " " + word
            else:
                lines.append(word)
        fits = len(lines) * size * 1.15 <= h - 60 and all(d.textlength(x, font=_font(size)) <= room for x in lines)
        if fits or size <= 50:
            break
        size -= 5
    top = h / 2 - (len(lines) - 1) * size * 1.15 / 2
    for n, line in enumerate(lines):
        _outlined(d, ((w - art.width) / 2, top + n * size * 1.15), line, _font(size), 9)
    image.save(out_path, "JPEG", quality=92)
    return out_path


def make_doodle_video(script: DoodleScript, run_dir: Path, voice: str, seed: int) -> tuple[Path, Path]:
    """Returns (video, thumbnail). The voice is done
    first: it's free, so if it fails no drawing quota has been spent."""
    print(f"[doodle] Speaking ({voice})...")
    narration = narrate(script, voice)
    print(f"[doodle] Drawing ({dict(Counter(s.kind for s in script.shots))})...")
    script, drawings = draw_shots(script, run_dir / "drawings", seed)
    if len(drawings) < 6:  # nearly everything got rejected -- not worth posting
        raise CloudflareUnavailable(f"only {len(drawings)} drawings came out usable")
    print(f"[doodle] Rendering {narration.duration:.0f}s of video...")
    video = render(script, drawings, narration, run_dir / "video.mp4")
    scenes = [i for i in sorted(drawings) if script.shots[i].kind == "scene"] or sorted(drawings)
    return video, make_thumbnail(script.title, drawings[scenes[0]], run_dir / "thumbnail.jpg")
