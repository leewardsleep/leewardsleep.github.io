"""DSP building blocks for the soundscape engine.

Everything here is stateful and chunk-continuous: a signal rendered in
10-second chunks is identical to the same signal rendered in one go, so a
10-hour master can stream to disk without ever living in memory.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

SR = 48_000  # sample rate used everywhere (YouTube's native audio rate)


# ---------------------------------------------------------------- filters ----

def lowpass(fc, order=2):
    return signal.butter(order, fc, "low", fs=SR, output="sos")


def highpass(fc, order=2):
    return signal.butter(order, fc, "high", fs=SR, output="sos")


def bandpass(lo, hi, order=2):
    return signal.butter(order, [lo, hi], "band", fs=SR, output="sos")


class Filter:
    """A cascade of biquads that remembers its state between chunks."""

    def __init__(self, sos, channels=2):
        self.sos = np.asarray(sos, dtype=np.float64)
        self.zi = np.zeros((self.sos.shape[0], 2, channels))

    def __call__(self, x):
        y, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
        return y


# --------------------------------------------------------- noise sources ----

# Paul Kellet's pinking filter (3 poles / 3 zeros), close to -3 dB/octave.
_PINK_B = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
_PINK_A = [1.0, -2.494956002, 2.017265875, -0.522189400]


def _rms_gain(b, a, n=1 << 16):
    _, h = signal.freqz(b, a, worN=n)
    return float(np.sqrt(np.mean(np.abs(h) ** 2)))


_PINK_GAIN = _rms_gain(_PINK_B, _PINK_A)
_BROWN_POLE = 0.9995
_BROWN_GAIN = 1.0 / np.sqrt(1.0 - _BROWN_POLE ** 2)


class Noise:
    """White, pink and brown noise at unit RMS, one independent stream per channel."""

    def __init__(self, rng, kind="pink", channels=2):
        self.rng, self.kind, self.ch = rng, kind, channels
        if kind == "pink":
            self.f = Filter(signal.tf2sos(_PINK_B, _PINK_A), channels)
            self.g = 1.0 / _PINK_GAIN
        elif kind == "brown":
            self.f = Filter(signal.tf2sos([1.0], [1.0, -_BROWN_POLE]), channels)
            self.g = 1.0 / _BROWN_GAIN
        else:
            self.f, self.g = None, 1.0

    def __call__(self, n):
        w = self.rng.standard_normal((n, self.ch))
        return w * self.g if self.f is None else self.f(w) * self.g


# ------------------------------------------------------- control signals ----

class SmoothRandom:
    """A slow random walk: cosine glides between random targets at random intervals."""

    def __init__(self, rng, lo, hi, tmin, tmax, start=None):
        self.rng, self.lo, self.hi, self.tmin, self.tmax = rng, lo, hi, tmin, tmax
        self.v0 = rng.uniform(lo, hi) if start is None else start
        self._next_segment()

    def _next_segment(self):
        self.v1 = self.rng.uniform(self.lo, self.hi)
        self.seg = max(1, int(self.rng.uniform(self.tmin, self.tmax) * SR))
        self.pos = 0

    def __call__(self, n):
        out = np.empty(n)
        i = 0
        while i < n:
            take = min(n - i, self.seg - self.pos)
            ph = (self.pos + np.arange(take)) / self.seg
            out[i:i + take] = self.v0 + (self.v1 - self.v0) * (0.5 - 0.5 * np.cos(np.pi * ph))
            i += take
            self.pos += take
            if self.pos >= self.seg:
                self.v0 = self.v1
                self._next_segment()
        return out


# ------------------------------------------------------------- grains -------

class GrainLayer:
    """Short sound events (drops, bubbles, crackles) placed at Poisson times.

    make(rng, k, L) returns a (k, L) array of mono grain waveforms; each grain
    gets a random pan. Tails that cross a chunk boundary carry into the next.
    rate is events/second; rate_mod (optional callable n -> array) scales it.
    """

    def __init__(self, rng, rate, length_s, make, amp=1.0, pan_spread=0.8,
                 rate_mod=None, channels=2):
        self.rng, self.rate, self.make, self.amp = rng, rate, make, amp
        self.L = max(8, int(length_s * SR))
        self.pan_spread, self.rate_mod, self.ch = pan_spread, rate_mod, channels
        self.carry = np.zeros((self.L, channels))

    def __call__(self, n):
        out = np.zeros((n + self.L, self.ch))
        out[: self.L] += self.carry
        if self.rate_mod is None:
            k = self.rng.poisson(self.rate * n / SR)
            starts = self.rng.integers(0, n, k)
        else:  # thinning against a time-varying rate
            mod = self.rate_mod(n)
            rmax = self.rate * max(1e-9, float(mod.max()))
            k0 = self.rng.poisson(rmax * n / SR)
            cand = self.rng.integers(0, n, k0)
            keep = self.rng.random(k0) < (self.rate * mod[cand]) / rmax
            starts = cand[keep]
            k = len(starts)
        if k:
            g = self.make(self.rng, k, self.L) * self.amp  # (k, L)
            pan = self.rng.uniform(-self.pan_spread, self.pan_spread, k)
            gl, gr = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
            idx = (starts[:, None] + np.arange(self.L)[None, :]).ravel()
            m = n + self.L
            out[:, 0] += np.bincount(idx, weights=(g * gl[:, None]).ravel(), minlength=m)[:m]
            out[:, 1] += np.bincount(idx, weights=(g * gr[:, None]).ravel(), minlength=m)[:m]
        self.carry = out[n:].copy()
        return out[:n]


def heavy_tail(rng, k, shape=1.6, cap=6.0):
    """Mostly small amplitudes with the occasional bigger one (capped)."""
    return np.minimum(rng.pareto(shape, k) + 0.2, cap) / cap


# --------------------------------------------------------- long events ------

class EventLayer:
    """Long one-off events (a thunder roll) rendered whole, mixed across chunks."""

    def __init__(self, channels=2):
        self.ch = channels
        self.pending = []  # list of [buffer, offset_into_current_chunk]

    def add(self, buf, offset):
        self.pending.append([buf, offset])

    def __call__(self, n):
        out = np.zeros((n, self.ch))
        keep = []
        for buf, off in self.pending:
            if off < n:
                a = max(0, off)
                b = min(n, off + len(buf))
                if b > a:
                    out[a:b] += buf[a - off: b - off]
            if off + len(buf) > n:
                keep.append([buf, off - n])
        self.pending = keep
        return out


# ------------------------------------------------------------- reverb -------

class Reverb:
    """Convolution with a synthetic decaying-noise room, decorrelated per channel."""

    def __init__(self, rng, rt60=1.6, damp_hz=4000, predelay_ms=12, channels=2):
        L = int(min(rt60 * 1.25, 4.0) * SR)
        t = np.arange(L) / SR
        env = 10 ** (-3 * t / rt60)
        ir = rng.standard_normal((L, channels)) * env[:, None]
        ir = signal.sosfilt(lowpass(damp_hz, 2), ir, axis=0)
        ir[: int(predelay_ms * SR / 1000)] = 0.0
        ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True))
        self.ir, self.ch = ir, channels
        self.tail = np.zeros((L - 1, channels))

    def __call__(self, x):
        n, L = len(x), len(self.ir)
        y = np.empty((n + L - 1, self.ch))
        for c in range(self.ch):
            y[:, c] = signal.oaconvolve(x[:, c], self.ir[:, c])
        y[: L - 1] += self.tail
        self.tail = y[n:].copy()
        return y[:n]


# ------------------------------------------------------------ limiter -------

class Limiter:
    """Look-ahead peak limiter (safety net only; the mixes are built not to need it).

    Output is delayed by 2 x lookahead (30 ms by default).
    """

    def __init__(self, ceiling_db=-1.5, lookahead_ms=15, channels=2):
        self.thr = 10 ** (ceiling_db / 20)
        self.W = max(2, int(lookahead_ms * SR / 1000))
        self.hist = np.zeros((4 * self.W, channels))
        self.gain_min = 1.0

    def __call__(self, x):
        n, W = len(x), self.W
        z = np.concatenate([self.hist, x])
        peak = np.abs(z).max(axis=1)
        g = np.minimum(1.0, self.thr / np.maximum(peak, 1e-12))
        g = uniform_filter1d(minimum_filter1d(g, 2 * W + 1, mode="nearest"), W, mode="nearest")
        out = z[2 * W: 2 * W + n] * g[2 * W: 2 * W + n, None]
        self.hist = z[-4 * W:]
        self.gain_min = min(self.gain_min, float(g[2 * W: 2 * W + n].min()))
        return out


# ------------------------------------------------------------ metering ------

_K1 = ([1.53512485958697, -2.69169618940638, 1.19839281085285],
       [1.0, -1.69065929318241, 0.73248077421585])
_K2 = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])


def integrated_lufs(x):
    """ITU-R BS.1770-4 integrated loudness of a (n, 2) signal at 48 kHz."""
    y = signal.lfilter(*_K1, x, axis=0)
    y = signal.lfilter(*_K2, y, axis=0)
    block, step = int(0.4 * SR), int(0.1 * SR)
    if len(y) < block:
        return -np.inf
    sq = np.cumsum(np.concatenate([np.zeros((1, y.shape[1])), y ** 2]), axis=0)
    starts = np.arange(0, len(y) - block + 1, step)
    z = (sq[starts + block] - sq[starts]) / block  # mean square per block, per channel
    zs = z.sum(axis=1)
    lk = -0.691 + 10 * np.log10(np.maximum(zs, 1e-20))
    gated = zs[lk > -70]
    if not len(gated):
        return -np.inf
    rel = -0.691 + 10 * np.log10(gated.mean()) - 10
    final = zs[(lk > -70) & (lk > rel)]
    return float(-0.691 + 10 * np.log10(final.mean()))


def true_peak_db(x):
    """Approximate true peak with 4x oversampling."""
    up = signal.resample_poly(x, 4, 1, axis=0)
    return float(20 * np.log10(max(np.abs(up).max(), 1e-12)))
