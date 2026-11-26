"""Render a short preview of a scene exactly as the real video starts:
the audio, the brighter opening fading to ultra-dim, the thumbnail and the
title it would get.

    python tools/make_preview.py --scene coastal_rainforest --seed 111 --minutes 4
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from engine.render import load_scenes, render_file  # noqa: E402
from pipeline import metadata  # noqa: E402
from visuals import assemble as va  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=4)
    ap.add_argument("--hours-label", type=float, default=10, help="length the real video will have")
    ap.add_argument("--out", default=str(ROOT / "out" / "previews"))
    a = ap.parse_args()

    scenes = load_scenes()
    channel = yaml.safe_load(open(ROOT / "config" / "channel.yaml"))["channel"]
    scene = scenes[a.scene]
    work = Path(a.out) / f"{a.scene}_{a.seed}"
    work.mkdir(parents=True, exist_ok=True)
    seconds = a.minutes * 60

    audio = work / "audio.m4a"
    stats = render_file(a.scene, a.seed, seconds, audio, scenes=scenes)
    vstats = va.render_clips(scene["visual"], a.seed, work, intro_gain=float(channel.get("intro_gain", 3.0)))
    meta = metadata.build(a.scene, scene, stats, a.hours_label, channel)
    video = Path(a.out) / f"preview_{a.scene}.mp4"
    va.assemble(work, audio, seconds, video, faststart=True)
    thumb = Path(a.out) / f"thumbnail_{a.scene}.jpg"
    va.thumbnail(work, meta["thumb"], thumb, template=scene["visual"]["template"])
    summary = {"audio": stats, "visual": vstats, "meta": meta, "video": str(video), "thumbnail": str(thumb)}
    (work / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"title": meta["title"], "video": str(video), "thumbnail": str(thumb),
                      "loop": vstats["loop"], "intro": vstats.get("intro"),
                      "lufs_calibration": stats["calibration_lufs"]}, indent=2))


if __name__ == "__main__":
    main()
