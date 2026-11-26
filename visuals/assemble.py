"""Builds a video's picture: a brighter opening that fades to ultra-dim, a
seamless dim loop, the thumbnail, then joins them with the audio.

The opening is a whole number of loops long, so it flows straight into the
loop. Everything is joined with the concat demuxer and stream copy: a
10-hour video costs one short encode, not ten hours of encoding.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np

from .common import FPS, VideoWriter
from .embers import Embers
from .silhouette import Silhouette
from .thumbnail import make_thumbnail

LOOP_SECONDS = {"embers": 60.0, "silhouette": 90.0}
THUMB_GAIN = {"embers": 4.5, "silhouette": 5.5}


def build_visual(spec, seed):
    template = spec.get("template", "embers")
    T = float(spec.get("loop_seconds", LOOP_SECONDS[template]))
    if template == "embers":
        return Embers(seed, T=T, brightness=float(spec.get("brightness", 1.0)))
    return Silhouette(seed, layout=spec.get("layout", "forest"), T=T, brightness=float(spec.get("brightness", 1.0)))


def intro_gain_curve(t, intro_len, gain, hold=30.0, tail=15.0):
    """Hold the brighter look, then ease down to the ultra-dim level."""
    if gain <= 1.0 or t >= intro_len - tail:
        return 1.0
    if t < hold:
        return gain
    u = (t - hold) / max(1e-6, intro_len - tail - hold)
    return 1.0 + (gain - 1.0) * (0.5 + 0.5 * math.cos(math.pi * u))


def render_clips(spec, seed, out_dir, intro_gain=3.0, intro_min_s=150.0, fps=FPS):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vis = build_visual(spec, seed)
    T = vis.T
    k = max(1, math.ceil(intro_min_s / T)) if intro_gain > 1.0 else 0
    intro_len = k * T
    stats = {"template": spec.get("template"), "layout": spec.get("layout"), "loop_seconds": T,
             "intro_seconds": intro_len, "intro_gain": intro_gain}
    if k:
        vw = VideoWriter(out_dir / "intro.mp4", fps=fps, seed=seed)
        for i in range(int(round(intro_len * fps))):
            t = i / fps
            vw.write(vis.frame(t % T) * intro_gain_curve(t, intro_len, intro_gain))
        stats["intro"] = vw.close()
    vw = VideoWriter(out_dir / "loop.mp4", fps=fps, seed=seed)
    for i in range(int(round(T * fps))):
        vw.write(vis.frame(i / fps))
    stats["loop"] = vw.close()
    np.save(out_dir / "thumb_base.npy", thumb_base(vis, spec.get("template")))
    return stats


def thumb_base(vis, template):
    """A brighter, fuller still for the thumbnail (it is seen in a lit room, not at night)."""
    gain = THUMB_GAIN.get(template, 4.0)
    if template == "embers":  # stack three moments for a denser spray, and warm firelight from below
        T = vis.T
        f = np.maximum.reduce([vis.frame(T * k).copy() for k in (0.21, 0.37, 0.63)]) * gain
        h, w = f.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        glow = np.exp(-(((xx - w * 0.62) / (0.38 * w)) ** 2 + ((yy - 1.1 * h) / (0.45 * h)) ** 2) / 2)
        f += glow[..., None] * np.array([95.0, 34.0, 8.0], np.float32)
    else:
        f = vis.frame(vis.T * 0.37).copy() * gain
    return np.clip(f, 0, 255).astype(np.uint8)


def assemble(clip_dir, audio_path, seconds, out_path, faststart=False):
    """Intro + enough loops to cover the audio, muxed with stream copy."""
    clip_dir, out_path = Path(clip_dir), Path(out_path)
    intro = clip_dir / "intro.mp4"
    loop = clip_dir / "loop.mp4"
    loop_len = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(loop)],
        capture_output=True, text=True, check=True).stdout.strip())
    intro_len = 0.0
    lines = []
    if intro.exists():
        intro_len = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(intro)],
            capture_output=True, text=True, check=True).stdout.strip())
        lines.append(f"file '{intro.resolve()}'")
    n = max(1, math.ceil((seconds - intro_len) / loop_len) + 1)
    lines += [f"file '{loop.resolve()}'"] * n
    lst = clip_dir / "concat.txt"
    lst.write_text("\n".join(lines) + "\n")
    tmp = out_path.with_name(out_path.stem + ".part.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
           "-i", str(audio_path), "-map", "0:v", "-map", "1:a", "-c", "copy", "-t", f"{seconds:.3f}"]
    if faststart:
        cmd += ["-movflags", "+faststart"]
    subprocess.run(cmd + [str(tmp)], check=True)
    tmp.replace(out_path)
    return out_path


def thumbnail(clip_dir, lines, out_path, template="embers"):
    base = np.load(Path(clip_dir) / "thumb_base.npy")
    return make_thumbnail(base, lines, out_path, warm=(template == "embers"))
