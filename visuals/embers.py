"""Ultra-dim rising embers with depth: far sparks are small, slow and faint;
near ones are larger, softer and quicker. Every motion completes a whole
number of cycles per loop, so the loop is seamless."""
from __future__ import annotations

import numpy as np

from .common import FPS, H, W, VideoWriter, smoothstep


class Embers:
    def __init__(self, seed, T=60.0, n=70, brightness=1.0, warmth=1.0, w=W, h=H):
        rng = np.random.default_rng(seed)
        self.T, self.w, self.h, self.warmth = T, w, h, warmth
        z = rng.random(n) ** 1.3                          # depth: 0 far .. 1 near
        bokeh = np.zeros(n, bool)
        bokeh[: max(3, n // 18)] = True                    # a few big out-of-focus sparks right by the lens
        z[bokeh] = rng.uniform(0.92, 1.0, bokeh.sum())
        k = np.where(z > 0.65, 2, 1)                       # near sparks cycle twice per loop
        self.L = T / k
        rise = (0.35 + 0.45 * rng.random(n)) * h * (0.55 + 0.6 * z)
        self.v = rise / self.L
        self.x0 = np.clip(rng.normal(w / 2, w * 0.2, n), 0.08 * w, 0.92 * w)
        self.y0 = h + rng.uniform(0, 140, n)
        self.phase = rng.uniform(0, 1, n) * self.L
        self.m1, self.A1, self.p1 = rng.integers(1, 4, n), rng.uniform(15, 70, n) * (0.4 + 0.8 * z), rng.uniform(0, 6.283, n)
        self.m2, self.A2, self.p2 = rng.integers(4, 9, n), rng.uniform(2, 10, n), rng.uniform(0, 6.283, n)
        self.q, self.pq = rng.integers(int(T * 0.6), int(T * 1.6), n), rng.uniform(0, 6.283, n)
        self.sigma = np.where(bokeh, rng.uniform(13, 20, n), 1.0 + 5.0 * z ** 2)
        self.peak = np.where(bokeh, 16.0, (0.28 + 0.72 * z) * 80.0) * brightness
        self.halo = np.where(bokeh, 0.0, 0.16)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        glow = np.exp(-(((xx - w / 2) / (0.45 * w)) ** 2 + ((yy - 1.18 * h) / (0.42 * h)) ** 2) / 2)
        self.glow = glow[..., None] * np.array([7.0, 2.4, 0.7], np.float32) * brightness

    def frame(self, t):
        T, w, h = self.T, self.w, self.h
        f = self.glow * (0.9 + 0.1 * np.sin(2 * np.pi * 3 * t / T))
        u = ((t + self.phase) % self.L) / self.L
        y = self.y0 - self.v * u * self.L
        x = (self.x0 + self.A1 * np.sin(2 * np.pi * self.m1 * t / T + self.p1)
             + self.A2 * np.sin(2 * np.pi * self.m2 * t / T + self.p2))
        life = smoothstep(0.0, 0.1, u) * (1 - smoothstep(0.45, 0.95, u))
        b = self.peak * life * (0.8 + 0.2 * np.sin(2 * np.pi * self.q * t / T + self.pq))
        heat = 1.0 - u
        cols = np.stack([np.ones_like(u), (0.22 + 0.5 * heat ** 1.5) * self.warmth ** -0.5,
                         0.04 + 0.22 * heat ** 3], axis=1)
        for i in np.nonzero(b > 0.3)[0]:
            s = self.sigma[i]
            sh = 3.2 * s if self.halo[i] else s
            r = int(3 * sh) + 2
            x0, x1 = max(0, int(x[i]) - r), min(w, int(x[i]) + r + 1)
            y0, y1 = max(0, int(y[i]) - r), min(h, int(y[i]) + r + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            dx = np.arange(x0, x1, dtype=np.float32) - x[i]
            dy = np.arange(y0, y1, dtype=np.float32) - y[i]
            r2 = dy[:, None] ** 2 + dx[None, :] ** 2
            prof = np.exp(-r2 / (2 * s * s))
            if self.halo[i]:
                prof += self.halo[i] * np.exp(-r2 / (2 * sh * sh))
            f[y0:y1, x0:x1] += prof[..., None] * (b[i] * cols[i])
        return f


def render(path, seed, T=60.0, fps=FPS, **kw):
    e = Embers(seed, T=T, **kw)
    vw = VideoWriter(path, fps=fps, seed=seed)
    for i in range(int(round(T * fps))):
        vw.write(e.frame(i / fps))
    return vw.close()
