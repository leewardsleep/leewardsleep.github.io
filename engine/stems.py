"""The stems: each one synthesizes a single layer of a scene from scratch.

No samples or recordings are used anywhere. Every stem returns (n, 2) float
arrays at roughly unit loudness; the mixer calibrates their levels in LU.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .dsp import (SR, EventLayer, Filter, GrainLayer, Noise, SmoothRandom,
                  bandpass, heavy_tail, highpass, lowpass)


def _t(L):
    return (np.arange(L) / SR)[None, :]


def _pan_gains(pan):
    a = (pan + 1) * np.pi / 4
    return np.cos(a) * np.sqrt(2), np.sin(a) * np.sqrt(2)


class Stem:
    label = "stem"
    kind = "bed"  # "bed" stems are calibrated by integrated loudness, "events" by peaks

    def __call__(self, n):  # pragma: no cover - interface
        raise NotImplementedError


class _ResonatorPatter:
    """Dense drop patter: Poisson impulses through a bank of short resonators.

    Much cheaper than one grain per drop, and at rain densities the ear hears
    texture, not individual pitches.
    """

    def __init__(self, rng, rate, f_lo, f_hi, q_lo, q_hi, bands=10):
        self.rng = rng
        freqs = np.exp(np.linspace(np.log(f_lo), np.log(f_hi), bands))
        freqs *= np.exp(rng.uniform(-0.08, 0.08, bands))
        self.filters = []
        for f in freqs:
            b, a = signal.iirpeak(f, rng.uniform(q_lo, q_hi), fs=SR)
            self.filters.append(Filter(signal.tf2sos(b, a)))
        self.rate_per_band = rate / bands

    def __call__(self, n, env=None):
        out = np.zeros((n, 2))
        for f in self.filters:
            x = np.zeros((n, 2))
            for c in range(2):
                k = self.rng.poisson(self.rate_per_band * n / SR)
                pos = self.rng.integers(0, n, k)
                amp = heavy_tail(self.rng, k, 1.5) * self.rng.choice((-1.0, 1.0), k)
                x[:, c] = np.bincount(pos, weights=amp, minlength=n)
            out += f(x)
        if env is not None:
            out *= env[:, None]
        return out * 6.0


# ------------------------------------------------------------------ rain ----

class RainOnLeaves(Stem):
    label = "rain on leaves"

    def __init__(self, rng, intensity=1.0, leaf_rate=1800, drip_rate=5.0, brightness=1.0):
        self.rng, self.intensity = rng, intensity
        self.swell = SmoothRandom(rng, 0.8, 1.12, 6, 22)
        self.bed_noise, self.body_noise = Noise(rng, "pink"), Noise(rng, "pink")
        self.bed_f = Filter(bandpass(500, 6500 * brightness, 2))
        self.body_f = Filter(bandpass(140, 800, 2))
        self.patter = _ResonatorPatter(rng, leaf_rate * intensity, 1100, 4800 * brightness, 2.5, 5.0)
        self._env = None

        def drips(rng, k, L):  # fat drops falling from the canopy onto lower leaves
            t = _t(L)
            f0 = np.exp(rng.uniform(np.log(380), np.log(1150), k))[:, None]
            tau = rng.uniform(0.008, 0.024, k)[:, None]
            f = f0 * (1 + rng.uniform(0.05, 0.3, k)[:, None] * t / tau)
            ph = 2 * np.pi * np.cumsum(f, axis=1) / SR
            env = np.exp(-t / tau) * (1 - np.exp(-t / 0.0006))
            tick = rng.standard_normal((k, L)) * np.exp(-t / 0.0007) * 0.25
            return (np.sin(ph) + tick) * env * rng.uniform(0.3, 1.0, k)[:, None]

        self.drips = GrainLayer(rng, drip_rate, 0.12, drips, amp=0.55, pan_spread=0.95)

    def __call__(self, n):
        env = self.swell(n) * self.intensity
        bed = self.bed_f(self.bed_noise(n)) * env[:, None] * 0.9
        body = self.body_f(self.body_noise(n)) * env[:, None] * 0.35
        return bed + body + self.patter(n, env) * 0.5 + self.drips(n)


class RainOnRoof(Stem):
    """Rain heard from inside a wooden cabin: duller patter, a roof 'drum', eaves drips."""
    label = "rain on a cabin roof"

    def __init__(self, rng, intensity=1.0, patter_rate=1100, muffle_hz=2200, drip_rate=1.2,
                 patter_lo=260.0, patter_hi=1500.0, q_lo=4.0, q_hi=8.0, drum=0.6):
        self.rng, self.intensity, self.drum_amt = rng, intensity, drum
        self.swell = SmoothRandom(rng, 0.82, 1.12, 8, 25)
        self.bed_noise, self.drum_noise = Noise(rng, "pink"), Noise(rng, "pink")
        self.bed_f = Filter(bandpass(250, muffle_hz, 2))
        self.drum_f = Filter(bandpass(70, 380, 2))
        self.patter = _ResonatorPatter(rng, patter_rate * intensity, patter_lo, patter_hi, q_lo, q_hi)
        self.muffle = Filter(lowpass(muffle_hz, 2))

        def eaves(rng, k, L):  # irregular drips off the eaves into a puddle
            t = _t(L)
            f0 = rng.uniform(520, 950, k)[:, None]
            tau = rng.uniform(0.010, 0.030, k)[:, None]
            f = f0 * (1 + rng.uniform(0.1, 0.45, k)[:, None] * t / tau)
            ph = 2 * np.pi * np.cumsum(f, axis=1) / SR
            env = np.exp(-t / tau) * (1 - np.exp(-t / 0.0008))
            return np.sin(ph) * env * rng.uniform(0.3, 1.0, k)[:, None]

        self.eaves = GrainLayer(rng, drip_rate, 0.15, eaves, amp=0.35, pan_spread=0.9)

    def __call__(self, n):
        env = self.swell(n) * self.intensity
        bed = self.bed_f(self.bed_noise(n)) * env[:, None]
        drum = self.drum_f(self.drum_noise(n)) * env[:, None] * self.drum_amt
        patter = self.muffle(self.patter(n, env)) * 0.7
        return bed + drum + patter + self.eaves(n)


# ----------------------------------------------------------------- ocean ----

class OceanSwell(Stem):
    """Slow waves: a sub-bass swell under a broadband wash that brightens as each wave breaks."""
    label = "ocean swells"

    def __init__(self, rng, period=11.0, period_sd=2.2, distance=0.5, sub=1.0):
        self.rng, self.period, self.period_sd = rng, period, period_sd
        self.distance, self.sub_amt = distance, sub
        self.noise = Noise(rng, "pink")
        self.lo, self.mid, self.hi = (Filter(lowpass(380, 2)), Filter(bandpass(380, 1500, 2)),
                                      Filter(bandpass(1500, 6000, 2)))
        self.sub_noise = Noise(rng, "brown", channels=1)
        self.sub_f = Filter(lowpass(95, 4), channels=1)
        self.waves = []  # [start (relative to current chunk), amp, rise, tau, pan]
        self.next_at = int(rng.uniform(0.5, 4.0) * SR)

    def _envelope(self, n):
        while self.next_at < n:
            self.waves.append([self.next_at, self.rng.uniform(0.55, 1.0), self.rng.uniform(2.4, 4.6),
                               self.rng.uniform(2.2, 4.4), self.rng.uniform(-0.7, 0.7)])
            gap = max(5.5, self.rng.normal(self.period, self.period_sd))
            self.next_at += int(gap * SR)
        self.next_at -= n
        e = np.zeros((n, 2))
        live = []
        for w in self.waves:
            start, amp, rise, tau, pan = w
            L = int((rise + 7 * tau) * SR)
            a, b = max(0, start), min(n, start + L)
            if b > a:
                tt = (np.arange(a, b) - start) / SR
                shape = np.where(tt < rise, (tt / rise) ** 2.2, np.exp(-(tt - rise) / tau))
                gl, gr = _pan_gains(pan)
                e[a:b, 0] += amp * shape * gl
                e[a:b, 1] += amp * shape * gr
            if start + L > n:
                w[0] = start - n
                live.append(w)
        self.waves = live
        return e / (1 + 0.35 * e)

    def __call__(self, n):
        e = self._envelope(n)
        x = self.noise(n)
        far = self.distance
        y = (self.lo(x) * (0.2 + e) + self.mid(x) * e ** 1.5 * (1 - 0.35 * far)
             + self.hi(x) * e ** 2.6 * 0.7 * (1 - 0.75 * far))
        em = e.mean(axis=1)
        sub = self.sub_f(self.sub_noise(n))[:, 0] * (0.3 + 0.7 * em) * 1.4 * self.sub_amt
        return y + sub[:, None]


# --------------------------------------------------------------- thunder ----

class DistantThunder(Stem):
    """Far-off rolls: slow attacks, no crack, low-passed hard. Never a jolt."""
    label = "distant thunder"
    kind = "events"

    def __init__(self, rng, interval=95.0, cutoff_lo=140.0, cutoff_hi=320.0, max_rolls=6):
        self.rng, self.interval = rng, interval
        self.cut = (cutoff_lo, cutoff_hi)
        self.max_rolls = int(max_rolls)
        self.events = EventLayer()
        self.next_at = int(rng.uniform(0.15, 0.6) * interval * SR)

    def make_event(self):
        rng = self.rng
        L = int(rng.uniform(9, 18) * SR)
        t = np.arange(L) / SR
        nb = Noise(rng, "brown")(L)
        width = rng.uniform(0.3, 0.7)
        x = np.stack([nb[:, 0] + width * nb[:, 1], nb[:, 0] - width * nb[:, 1]], axis=1)
        fc = rng.uniform(*self.cut)
        x = signal.sosfilt(lowpass(fc, 4), x, axis=0)
        x += signal.sosfilt(bandpass(fc, min(fc * 2.2, 900), 2), Noise(rng, "pink")(L), axis=0) * 0.2
        env = np.zeros(L)
        offset = 0.0
        for j in range(int(rng.integers(2, self.max_rolls + 1))):
            a, tau = rng.uniform(0.5, 1.6), rng.uniform(1.0, 3.2)
            amp = rng.uniform(0.45, 1.0) * 0.85 ** j
            tt = t - offset
            env += amp * np.where(tt < 0, 0.0, np.where(tt < a, 0.5 - 0.5 * np.cos(np.pi * np.clip(tt / a, 0, 1)),
                                                        np.exp(-(tt - a) / tau)))
            offset += rng.uniform(0.4, 2.6)
        flutter = signal.sosfilt(lowpass(5.0, 2), rng.standard_normal(L))
        flutter /= flutter.std() + 1e-9
        env *= np.clip(1 + 0.3 * flutter, 0.35, 1.7)
        env *= np.minimum(1.0, (L - np.arange(L)) / (1.5 * SR))
        env /= env.max()
        gl, gr = _pan_gains(rng.uniform(-0.6, 0.6))
        x *= env[:, None] * rng.uniform(0.55, 1.0) / (np.sqrt((x ** 2).mean()) + 1e-9)
        x[:, 0] *= gl
        x[:, 1] *= gr
        return x

    def __call__(self, n):
        while self.next_at < n:
            self.events.add(self.make_event(), self.next_at)
            gap = self.interval * np.exp(self.rng.normal(0, 0.45))
            self.next_at += int(max(25.0, gap) * SR)
        self.next_at -= n
        return self.events(n)


# ------------------------------------------------------------------ wind ----

class WindInTrees(Stem):
    label = "wind in the trees"

    def __init__(self, rng, gustiness=1.0):
        self.noise = Noise(rng, "pink")
        self.b1 = Filter(bandpass(160, 600, 2))
        self.b2 = Filter(bandpass(600, 1800, 2))
        self.b3 = Filter(bandpass(1800, 5000, 2))
        self.gust = SmoothRandom(rng, 0.1, min(1.0, 0.7 * gustiness + 0.3), 4, 14)
        self.side = SmoothRandom(rng, -0.25, 0.25, 3, 9)

    def __call__(self, n):
        x = self.noise(n)
        g, d = self.gust(n), self.side(n)
        G = np.clip(np.stack([g * (1 + d), g * (1 - d)], axis=1), 0, 1.3)
        return self.b1(x) * (0.3 + 0.7 * G) + self.b2(x) * G ** 1.5 * 0.8 + self.b3(x) * G ** 2.6 * 0.55


# ----------------------------------------------------------------- water ----

class Creek(Stem):
    label = "a small creek"

    def __init__(self, rng, rate=90.0, size=1.0):
        def bubbles(rng, k, L):
            t = _t(L)
            f0 = np.exp(rng.uniform(np.log(380), np.log(1500), k))[:, None] / size
            tau = rng.uniform(0.006, 0.022, k)[:, None]
            f = f0 * (1 + rng.uniform(0.15, 0.9, k)[:, None] * 0.25 * t / tau)
            ph = 2 * np.pi * np.cumsum(f, axis=1) / SR
            env = np.exp(-t / tau) * (1 - np.exp(-t / 0.0008))
            return np.sin(ph) * env * heavy_tail(rng, k)[:, None]

        self.bubbles = GrainLayer(rng, rate, 0.09, bubbles, pan_spread=0.7)
        self.noise = Noise(rng, "pink")
        self.bed = Filter(bandpass(250, 2600, 2))
        self.flow = SmoothRandom(rng, 0.8, 1.1, 5, 15)

    def __call__(self, n):
        return self.bubbles(n) * 1.2 + self.bed(self.noise(n)) * self.flow(n)[:, None] * 0.3


# ------------------------------------------------------------------ fire ----

class Fireplace(Stem):
    """A wood fire across the room: soft roar, rounded crackles, the odd log pop."""
    label = "a crackling fire"

    def __init__(self, rng, crackle_rate=7.0, pop_rate=0.3, roar=1.0):
        self.rng, self.roar_amt = rng, roar
        self.roar_noise = Noise(rng, "brown")
        self.roar_f = Filter(lowpass(280, 2))
        self.flicker = SmoothRandom(rng, 0.55, 1.0, 0.3, 1.6)
        self.burst = SmoothRandom(rng, 0.15, 2.0, 0.6, 3.5)
        self._burst = None

        def crackles(rng, k, L):
            t = _t(L)
            tau = rng.uniform(0.0005, 0.0025, k)[:, None]
            env = np.exp(-t / tau) * (1 - np.exp(-t / 0.00018))
            return rng.standard_normal((k, L)) * env * heavy_tail(rng, k, 1.4)[:, None]

        self.crackle = GrainLayer(rng, crackle_rate, 0.014, crackles, amp=1.6, pan_spread=0.3,
                                  rate_mod=lambda n: self._burst)
        self.crackle_f = Filter(bandpass(700, 4500, 2))

        def pops(rng, k, L):
            t = _t(L)
            f = rng.uniform(110, 280, k)[:, None]
            tau = rng.uniform(0.015, 0.04, k)[:, None]
            body = np.sin(2 * np.pi * f * t) * np.exp(-t / tau) * (1 - np.exp(-t / 0.001))
            click = rng.standard_normal((k, L)) * np.exp(-t / 0.0018) * 0.35
            return (body + click) * rng.uniform(0.4, 1.0, k)[:, None]

        self.pop = GrainLayer(rng, pop_rate, 0.2, pops, amp=0.5, pan_spread=0.25)
        self.hiss_noise = Noise(rng, "pink")
        self.hiss_f = Filter(bandpass(2500, 6500, 2))
        self.hiss_env = SmoothRandom(rng, 0.0, 1.0, 1, 5)

    def __call__(self, n):
        self._burst = self.burst(n)
        roar = self.roar_f(self.roar_noise(n)) * (self.flicker(n) * self.roar_amt)[:, None]
        crackle = self.crackle_f(self.crackle(n))
        hiss = self.hiss_f(self.hiss_noise(n)) * (self.hiss_env(n) * 0.06)[:, None]
        return roar + crackle + self.pop(n) + hiss


class RoomTone(Stem):
    """The quiet body of a wooden room: low air and the faintest hum of space."""
    label = "cabin room tone"

    def __init__(self, rng):
        self.low_noise, self.mid_noise = Noise(rng, "brown"), Noise(rng, "pink")
        self.low_f, self.mid_f = Filter(lowpass(140, 2)), Filter(bandpass(150, 600, 2))

    def __call__(self, n):
        return self.low_f(self.low_noise(n)) + self.mid_f(self.mid_noise(n)) * 0.4


STEMS = {
    "rain_leaves": RainOnLeaves,
    "rain_roof": RainOnRoof,
    "ocean": OceanSwell,
    "thunder": DistantThunder,
    "wind": WindInTrees,
    "creek": Creek,
    "fire": Fireplace,
    "room": RoomTone,
}
