"""Render a scene to an audio file of any length, streaming in chunks.

    python -m engine.render --scene coastal_rainforest --seed 7 --minutes 3 --out out/test.flac
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from .dsp import SR, Limiter, integrated_lufs, true_peak_db
from .mix import Mix, short_term_lufs

ROOT = Path(__file__).resolve().parents[1]

CODECS = {
    ".flac": ["-c:a", "flac", "-sample_fmt", "s16"],
    ".wav": ["-c:a", "pcm_s16le"],
    ".m4a": ["-c:a", "aac", "-b:a", "256k"],
    ".mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
}


def load_scenes(path=None):
    with open(path or ROOT / "config" / "scenes.yaml") as f:
        return yaml.safe_load(f)


class FfmpegSink:
    def __init__(self, out_path, extra_args=None, sample_rate_out=None):
        out_path = Path(out_path)
        args = CODECS.get(out_path.suffix.lower(), []) if extra_args is None else extra_args
        rate = ["-ar", str(sample_rate_out)] if sample_rate_out else []
        self.tmp = out_path.with_name(out_path.stem + ".part" + out_path.suffix)
        self.out = out_path
        self.p = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2",
             "-i", "pipe:0", *args, *rate, str(self.tmp)], stdin=subprocess.PIPE)

    def __call__(self, block):
        self.p.stdin.write(np.ascontiguousarray(block, dtype="<f4").tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding audio")
        self.tmp.replace(self.out)


def render(scene: dict, seed: int, seconds: float, sink, chunk_s=10.0, calib_s=150.0,
           fade_in_s=8.0, fade_out_s=20.0, target_lufs=None, progress=None):
    """Stream a scene into sink(block). Returns stats for the metadata sidecar."""
    t0 = time.time()
    mix = Mix(scene, seed)
    target = float(target_lufs if target_lufs is not None else scene.get("target_lufs", -20.0))
    total = int(seconds * SR)
    chunk = int(chunk_s * SR)
    limiter = Limiter(ceiling_db=float(scene.get("ceiling_db", -1.5)))

    # 1) the opening minutes double as loudness calibration
    head_n = min(total, int(calib_s * SR))
    head = np.concatenate([mix(min(chunk, head_n - i)) for i in range(0, head_n, chunk)])
    measured = integrated_lufs(head)
    gain = 10 ** ((target - measured) / 20)
    st = short_term_lufs(head * gain)
    stats = {"target_lufs": target, "calibration_lufs": round(measured, 2), "gain_db": round(20 * np.log10(gain), 2),
             "head_true_peak_db": round(true_peak_db(head[: 30 * SR] * gain), 2),
             "head_short_term_max_minus_median_lu": round(float(st.max() - np.median(st)), 2)}

    fi, fo = int(fade_in_s * SR), int(fade_out_s * SR)

    def emit(block, start):
        idx = start + np.arange(len(block))
        g = np.ones(len(block))
        if start < fi:
            g = np.minimum(g, np.sin(0.5 * np.pi * np.clip(idx / fi, 0, 1)))
        if start + len(block) > total - fo:
            g = np.minimum(g, np.sin(0.5 * np.pi * np.clip((total - idx) / fo, 0, 1)))
        sink(limiter(block * gain * g[:, None]))

    for i in range(0, head_n, chunk):
        emit(head[i: i + chunk], i)
    pos = head_n
    while pos < total:
        n = min(chunk, total - pos)
        emit(mix(n), pos)
        pos += n
        if progress and (pos // chunk) % 60 == 0:
            progress(pos / total)
    stats.update(mix.describe())
    stats["limiter_min_gain_db"] = round(20 * np.log10(max(limiter.gain_min, 1e-9)), 2)
    stats["seconds"] = seconds
    stats["render_time_s"] = round(time.time() - t0, 1)
    stats["speed_x_realtime"] = round(seconds / max(1e-6, time.time() - t0), 1)
    return stats


def render_file(scene_id, seed, seconds, out_path, scenes=None, **kw):
    scenes = scenes or load_scenes()
    scene = scenes[scene_id]
    sink = FfmpegSink(out_path, sample_rate_out=kw.pop("sample_rate_out", None))
    try:
        stats = render(scene, seed, seconds, sink, **kw)
    finally:
        sink.close()
    stats.update({"scene": scene_id, "scene_name": scene.get("name", scene_id), "file": str(out_path)})
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats")
    a = ap.parse_args()
    stats = render_file(a.scene, a.seed, a.minutes * 60, a.out,
                        progress=lambda p: print(f"  {p:5.1%}", flush=True))
    print(json.dumps(stats, indent=2))
    if a.stats:
        Path(a.stats).write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
