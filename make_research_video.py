#!/usr/bin/env python3
"""Researches a how-your-body-works question in PubMed and makes a doodle
Short from it, kept on this machine (nothing is uploaded):

    python make_research_video.py "Why do knuckles crack, and is it bad for you?"

Writes output/research/<id>/: video.mp4, thumbnail.jpg, description.txt
(with every paper used) and research.json (the papers, the claims with their
exact quotes, and which line of the script rests on which claim).
"""

from __future__ import annotations

import sys

from pipeline import research
from pipeline.config import OUTPUT_DIR
from pipeline.doodle_video import make_doodle_video

VOICE = "am_onyx"


def main(topic: str) -> None:
    found = research.research(topic)
    script = research.write_script(found)
    run_dir = OUTPUT_DIR / "research" / script.id
    run_dir.mkdir(parents=True, exist_ok=True)
    research.save(found, script, run_dir / "research.json")
    (run_dir / "description.txt").write_text(f"{script.title}\n\n{script.description}\n")
    print(f"[research] Script: {script.title}")
    for shot in script.shots:
        print(f"   {shot.narration}  {shot.claims or ''}")
    video, thumbnail = make_doodle_video(script, run_dir, VOICE, seed=7)
    print(f"[research] Done: {video}")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "Why do knuckles crack, and is it bad for you?")
