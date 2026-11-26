"""Ultra-dim night landscape: layered ridges, a veiled moon, drifting cloud
and mist, and black foreground conifers that sway a few pixels.

layout="forest": a tree-lined valley.  layout="coast": a cove with a moon path
on the water. Every moving part completes whole cycles per loop (seamless).
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .common import FPS, H, W, VideoWriter


def fft_noise(rng, shape, beta=2.2, aniso=1.0):
    """Smooth noise that tiles in both directions (used for cloud and mist)."""
    hh, ww = shape
    ky = np.fft.fftfreq(hh)[:, None]
    kx = np.fft.rfftfreq(ww)[None, :]
    k = np.sqrt((kx * aniso) ** 2 + ky ** 2)
    k[0, 0] = 1.0
    spec = (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape)) / k ** (beta / 2)
    spec[0, 0] = 0
    n = np.fft.irfft2(spec, s=(hh, ww))
    return ((n - n.mean()) / n.std()).astype(np.float32)


def _conifer(draw, x, base, height, width, rng, s):
    """A spruce/cedar outline: many shallow, irregular, slightly drooping tiers."""
    tiers = int(rng.integers(24, 38))
    top = base - height
    th = height * 0.93 / tiers
    lean = rng.uniform(-0.015, 0.015) * height
    right, left = [(x + lean, top)], []
    for i in range(tiers):
        frac = (i + 1) / tiers
        y = top + frac * height * 0.93
        cx = x + lean * (1 - frac)
        for side, pts in ((1, right), (-1, left)):
            half = width / 2 * frac ** 0.8 * rng.uniform(0.7, 1.15)
            if rng.random() < 0.12:  # a sparse tier lets the sky through
                half *= rng.uniform(0.45, 0.7)
            pts += [(cx + side * half * rng.uniform(0.6, 0.82), y - th * 0.55),
                    (cx + side * half, y + th * rng.uniform(0.05, 0.35))]
    tw = max(2.0, width * 0.04)
    right.append((x + tw, base))
    left.append((x - tw, base))
    poly = right + left[::-1]
    draw.polygon([(px * s, py * s) for px, py in poly], fill=255)


def _ridge(rng, w, base, amp, rough=0.3):
    x = np.arange(w)
    y = np.full(w, float(base))
    for f in range(1, 9):
        y += amp / f ** 1.1 * np.sin(2 * np.pi * (f * x / w + rng.random()))
    y += rough * amp * np.convolve(rng.standard_normal(w), np.ones(25) / 25, mode="same")
    return y


def _mask_below(line, h):
    return (np.arange(h)[:, None] >= line[None, :]).astype(np.float32)


class Silhouette:
    def __init__(self, seed, layout="forest", T=120.0, w=W, h=H, brightness=1.0):
        rng = np.random.default_rng(seed)
        self.T, self.w, self.h, self.layout = T, w, h, layout
        hor = int((0.60 if layout == "forest" else 0.56) * h)
        self.hor = hor
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        b = brightness

        # sky and a veiled moon
        t_sky = np.clip(yy / hor, 0, 1)[..., None] ** 1.7
        sky = (np.array([1.2, 1.6, 3.2]) + np.array([6.3, 7.4, 10.3]) * t_sky) * b
        left_moon = rng.random() < 0.5
        self.mx = (rng.uniform(0.2, 0.36) if left_moon else rng.uniform(0.64, 0.8)) * w
        self.my = rng.uniform(0.13, 0.24) * h
        r2 = (xx - self.mx) ** 2 + (yy - self.my) ** 2
        moon = (np.exp(-r2 / (2 * 280 ** 2))[..., None] * np.array([6.0, 6.5, 8.0])
                + np.exp(-r2 / (2 * 55 ** 2))[..., None] * np.array([5.0, 5.5, 6.5])
                + (1 / (1 + np.exp(np.clip((np.sqrt(r2) - 17) / 1.5, -50, 50))))[..., None]
                * np.array([9.0, 9.5, 10.5])) * b
        self.skylight = (sky + moon).astype(np.float32)
        bg = self.skylight.copy()
        sky_vis = np.ones((h, w), np.float32)
        sky_vis[hor:] = 0

        # far ridge (lightest, hazy)
        far_col = np.array([5.4, 6.4, 9.8]) * b
        if layout == "forest":
            far = _ridge(rng, w, hor - 0.07 * h, 0.05 * h)
        else:  # a headland on the side away from the moon, sloping into the sea
            side = np.linspace(1, 0, w) if left_moon is False else np.linspace(0, 1, w)
            far = hor - 0.11 * h * np.clip(side * 1.6 - 0.45, 0, 1) ** 0.8 + 0.01 * h
            far += np.convolve(rng.standard_normal(w), np.ones(31) / 31, mode="same") * 3
        fm = _mask_below(far, h)
        bg = bg * (1 - fm[..., None]) + far_col * fm[..., None]
        sky_vis *= 1 - fm

        S = 2  # supersampling for clean edges
        if layout == "forest":
            # mid ridge crowded with small conifers
            mid = _ridge(rng, w, hor + 0.01 * h, 0.03 * h, rough=0.5)
            img = Image.new("L", (w * S, h * S), 0)
            d = ImageDraw.Draw(img)
            d.polygon([(0, h * S)] + [(x * S, mid[x] * S) for x in range(0, w, 4)] + [(w * S, h * S)], fill=255)
            x = -10.0
            while x < w + 10:
                hgt = rng.uniform(22, 85)
                _conifer(d, x, mid[int(np.clip(x, 0, w - 1))] + 6, hgt, hgt * rng.uniform(0.3, 0.45), rng, S)
                x += rng.uniform(6, 22)
            mm = np.asarray(img.resize((w, h), Image.LANCZOS), np.float32) / 255
            mid_col = np.array([2.6, 3.2, 5.2]) * b
            bg = bg * (1 - mm[..., None]) + mid_col * mm[..., None]
            sky_vis *= 1 - mm
            self.mist_y, self.mist_h = int(hor - 0.02 * h), int(0.2 * h)
        else:
            # the sea: dark water lit faintly near the horizon
            sea_t = np.clip((yy - hor) / (h - hor), 0, 1)[..., None]
            sea = (np.array([5.0, 6.0, 9.5]) * (1 - sea_t) ** 1.5 + np.array([0.8, 1.0, 2.0]) * sea_t) * b
            sm = (yy >= hor).astype(np.float32)[..., None]
            bg = bg * (1 - sm) + sea * sm
            self.mist_y, self.mist_h = int(hor - 0.06 * h), int(0.12 * h)
            # the moon path: streaks that widen toward the viewer and twinkle slowly
            n = 240
            v = rng.random(n) ** 1.3
            self.gy = hor + 4 + v * (h - hor - 10)
            self.gx = self.mx + rng.normal(0, 1, n) * (14 + 150 * v)
            self.gsx = 2.0 + 11 * v + rng.uniform(0, 3, n)
            self.gsy = 0.6 + 0.9 * v
            self.gb = rng.uniform(6, 15, n) * (1 - 0.35 * v) * b
            self.gq = rng.integers(int(T / 10), int(T / 3), n)
            self.gp = rng.uniform(0, 6.283, n)
        self.static = bg.astype(np.float32)
        self.sky_vis = sky_vis[:hor].astype(np.float32)

        # drifting cloud veil and mist, both tile horizontally so the drift loops
        self.cloud = fft_noise(rng, (hor, w), beta=2.4, aniso=3.0)
        self.mist = fft_noise(rng, (self.mist_h, w), beta=2.6, aniso=4.0)
        prof = np.exp(-((np.arange(self.mist_h) - self.mist_h / 2) / (self.mist_h / 4.2)) ** 2 / 2)
        self.mist_alpha_prof = prof[:, None].astype(np.float32)
        self.mist_col = (np.array([15.0, 17.0, 23.0]) * b).astype(np.float32)

        # foreground trees (pure black), rooted below the frame
        img = Image.new("L", (w * S, h * S), 0)
        d = ImageDraw.Draw(img)
        if layout == "forest":
            groups = [(-0.06, 0.24, rng.integers(3, 6)), (0.74, 1.06, rng.integers(3, 6)), (0.3, 0.7, rng.integers(1, 3))]
            for lo, hi, cnt in groups:
                for _ in range(int(cnt)):
                    small = lo > 0.25 and hi < 0.75
                    hgt = rng.uniform(0.14, 0.3) * h if small else rng.uniform(0.55, 0.98) * h
                    _conifer(d, rng.uniform(lo, hi) * w, h + 20, hgt, hgt * rng.uniform(0.28, 0.42), rng, S)
            ground = h - 0.035 * h + np.convolve(rng.standard_normal(w), np.ones(61) / 61, mode="same") * 8
        else:
            lo, hi = (0.7, 1.06) if left_moon else (-0.06, 0.3)
            for _ in range(int(rng.integers(3, 6))):
                hgt = rng.uniform(0.5, 0.95) * h
                _conifer(d, rng.uniform(lo, hi) * w, h + 20, hgt, hgt * rng.uniform(0.28, 0.42), rng, S)
            slope = np.linspace(1, 0, w) if left_moon else np.linspace(0, 1, w)
            ground = h - (0.05 + 0.1 * slope ** 2) * h + np.convolve(rng.standard_normal(w), np.ones(41) / 41, mode="same") * 10
        d.polygon([(0, h * S)] + [(x * S, ground[x] * S) for x in range(0, w, 4)] + [(w * S, h * S)], fill=255)
        fg = np.asarray(img.resize((w, h), Image.LANCZOS), np.float32) / 255
        rows = np.nonzero(fg.max(axis=1) > 0)[0]
        self.fg_top = int(rows.min()) if len(rows) else h
        self.fg = fg[self.fg_top:]
        hh = h - self.fg_top
        lift = np.clip((h - np.arange(self.fg_top, h)) / (0.8 * h), 0, 1) ** 1.6
        self.sway_amp = (lift * rng.uniform(3.0, 5.0)).astype(np.float32)[:, None]
        self.m1, self.m2 = max(1, round(T / 8.5)), max(1, round(T / 23))
        self.sp1, self.sp2 = rng.uniform(0, 6.283, 2)
        self.wave_k = 2 * np.pi / rng.uniform(1800, 2800)
        self.cols = np.arange(w, dtype=np.float32)[None, :]
        self.rows_idx = np.arange(hh)[:, None]
        self.buf = np.empty((h, w, 3), np.float32)

    @staticmethod
    def _shift(tex, px):
        """Horizontal scroll with sub-pixel blending; wraps because the textures tile."""
        i = int(np.floor(px))
        a = px - i
        r0 = np.roll(tex, i, axis=1)
        return r0 * (1 - a) + np.roll(r0, 1, axis=1) * a

    def frame(self, t):
        T, w, h, hor = self.T, self.w, self.h, self.hor
        f = self.buf
        np.copyto(f, self.static)
        # cloud veil drifts one full tile per loop
        c = self._shift(self.cloud, (t / T) * w)
        f[:hor] += self.skylight[:hor] * (0.22 * np.clip(c, -2.5, 2.5) * self.sky_vis)[..., None]
        # mist drifts the other way
        m = self._shift(self.mist, -(t / T) * w)
        a = np.clip(0.45 + 0.3 * m, 0, 1) ** 2 * 0.32 * self.mist_alpha_prof
        y0, y1 = self.mist_y, self.mist_y + self.mist_h
        f[y0:y1] = f[y0:y1] * (1 - a[..., None]) + self.mist_col * a[..., None]
        if self.layout == "coast":
            tw = (0.5 + 0.5 * np.sin(2 * np.pi * self.gq * t / T + self.gp)) ** 3
            for i in np.nonzero(tw > 0.04)[0]:
                sx, sy = self.gsx[i], self.gsy[i]
                x0, x1 = max(0, int(self.gx[i] - 3 * sx)), min(w, int(self.gx[i] + 3 * sx) + 1)
                yy0, yy1 = max(hor, int(self.gy[i] - 3 * sy)), min(h, int(self.gy[i] + 3 * sy) + 2)
                if x0 >= x1 or yy0 >= yy1:
                    continue
                gx = np.exp(-((np.arange(x0, x1) - self.gx[i]) / sx) ** 2 / 2)
                gy = np.exp(-((np.arange(yy0, yy1) - self.gy[i]) / sy) ** 2 / 2)
                f[yy0:yy1, x0:x1] += (gy[:, None] * gx[None, :])[..., None] * (
                    self.gb[i] * tw[i] * np.array([0.9, 0.95, 1.0], np.float32))
        # the foreground sways: a slow wave travelling through the canopy
        ph = (np.sin(2 * np.pi * self.m1 * t / T + self.sp1 + self.wave_k * self.cols)
              + 0.5 * np.sin(2 * np.pi * self.m2 * t / T + self.sp2 + 0.6 * self.wave_k * self.cols))
        src = self.cols - self.sway_amp * ph
        x0 = np.clip(np.floor(src).astype(np.int32), 0, w - 2)
        fr = np.clip(src - x0, 0, 1)
        fg = self.fg[self.rows_idx, x0] * (1 - fr) + self.fg[self.rows_idx, x0 + 1] * fr
        f[self.fg_top:] *= (1 - fg)[..., None]
        return f


def render(path, seed, layout="forest", T=120.0, fps=FPS, **kw):
    s = Silhouette(seed, layout=layout, T=T, **kw)
    vw = VideoWriter(path, fps=fps, seed=seed)
    for i in range(int(round(T * fps))):
        vw.write(s.frame(i / fps))
    return vw.close()
