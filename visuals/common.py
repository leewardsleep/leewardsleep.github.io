"""Shared helpers for the visual loops: the encoder pipe and brightness stats."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

W, H, FPS = 1920, 1080, 30


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class VideoWriter:
    """Pipes float RGB frames (0..255) into x264. Writes to a .part.mp4 and renames on success."""

    def __init__(self, path, w=W, h=H, fps=FPS, crf=20, seed=0):
        self.out = Path(path)
        self.tmp = self.out.with_name(self.out.stem + ".part.mp4")
        # a fixed dither pattern stops banding in the near-black gradients and costs almost no bitrate
        self.dither = np.random.default_rng(seed).random((h, w, 3), dtype=np.float32) - 0.5
        self.frames, self.sum_luma, self.max_val = 0, 0.0, 0.0
        self.p = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", str(crf), "-x264-params", "aq-mode=3", "-pix_fmt", "yuv420p", "-g", str(fps * 2),
             "-movflags", "+faststart", str(self.tmp)], stdin=subprocess.PIPE)

    def write(self, frame):
        q = np.clip(frame + self.dither, 0, 255).astype(np.uint8)
        if self.frames % 15 == 0:  # sample brightness stats cheaply
            self.sum_luma += float((0.2126 * q[..., 0] + 0.7152 * q[..., 1] + 0.0722 * q[..., 2]).mean())
            self.max_val = max(self.max_val, float(q.max()))
        self.frames += 1
        self.p.stdin.write(q.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding video")
        self.tmp.replace(self.out)
        samples = max(1, (self.frames + 14) // 15)
        mean_luma = self.sum_luma / samples
        return {"frames": self.frames, "mean_luma_8bit": round(mean_luma, 2),
                "mean_brightness_pct": round(100 * mean_luma / 255, 2), "peak_value_8bit": int(self.max_val)}


def save_png(frame, path, gain=1.0):
    from PIL import Image
    Image.fromarray(np.clip(frame * gain, 0, 255).astype(np.uint8)).save(path)
