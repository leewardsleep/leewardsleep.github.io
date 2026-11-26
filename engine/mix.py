"""Scene mixer: picks a unique variation of a scene from a seed, levels the
stems in LU, adds a shared room/forest reverb, then the master filters."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dsp import SR, Filter, Reverb, highpass, integrated_lufs, lowpass
from .stems import STEMS


def pick(value, rng):
    """[lo, hi] -> a uniform draw; anything else is returned as is."""
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        return float(rng.uniform(value[0], value[1]))
    return value


def short_term_lufs(x, window_s=3.0, step_s=1.0):
    """Short-term loudness series (3 s windows), used to check event peaks."""
    from scipy import signal as _s
    from .dsp import _K1, _K2
    y = _s.lfilter(*_K2, _s.lfilter(*_K1, x, axis=0), axis=0)
    w, st = int(window_s * SR), int(step_s * SR)
    if len(y) < w:
        return np.array([integrated_lufs(x)])
    sq = np.cumsum(np.concatenate([np.zeros((1, 2)), y ** 2]), axis=0)
    s = np.arange(0, len(y) - w + 1, st)
    z = ((sq[s + w] - sq[s]) / w).sum(axis=1)
    return -0.691 + 10 * np.log10(np.maximum(z, 1e-20))


@dataclass
class Layer:
    type: str
    label: str
    stem: object
    gain: float
    pan: float
    send: float
    muffle: Filter | None
    level_lu: float
    params: dict = field(default_factory=dict)


class Mix:
    def __init__(self, scene: dict, seed: int, calibrate: bool = True):
        self.scene, self.seed = scene, int(seed)
        rng = np.random.default_rng(self.seed)
        self.layers: list[Layer] = []
        for spec in scene["stems"]:
            # every draw happens whether or not the stem is used, so a seed always means the same mix
            include = rng.random() < float(spec.get("probability", 1.0))
            params = {k: pick(v, rng) for k, v in spec.get("params", {}).items()}
            level = float(pick(spec.get("level_lu", 0.0), rng))
            pan = float(pick(spec.get("pan", 0.0), rng))
            send = float(pick(spec.get("reverb_send", 0.3), rng))
            stem_seed = int(rng.integers(2 ** 62))
            if not include:
                continue
            cls = STEMS[spec["type"]]
            muffle_hz = spec.get("muffle_hz")
            ref = self._reference(cls, params, stem_seed, muffle_hz) if calibrate else 0.0
            self.layers.append(Layer(
                type=spec["type"], label=spec.get("label", cls.label),
                stem=cls(np.random.default_rng(stem_seed), **params),
                gain=10 ** ((level - ref) / 20), pan=pan, send=send,
                muffle=Filter(lowpass(muffle_hz, 2)) if muffle_hz else None,
                level_lu=level, params=params))
        rv = scene.get("reverb", {})
        self.reverb = Reverb(rng, rt60=float(pick(rv.get("rt60", 1.5), rng)),
                             damp_hz=float(pick(rv.get("damp_hz", 4000), rng)),
                             predelay_ms=float(pick(rv.get("predelay_ms", 12), rng)))
        self.wet_gain = 10 ** (float(pick(rv.get("wet_db", -10), rng)) / 20)
        self.lowpass_hz = float(pick(scene.get("lowpass_hz", 7000), rng))
        self.highpass_hz = float(scene.get("highpass_hz", 25))
        self.hp = Filter(highpass(self.highpass_hz, 4))
        self.lp = Filter(lowpass(self.lowpass_hz, 4))

    @staticmethod
    def _reference(cls, params, seed, muffle_hz):
        """Loudness of a stem on its own: integrated for beds, typical peak for events."""
        probe = cls(np.random.default_rng(seed ^ 0x5EED5EED), **params)
        mf = Filter(lowpass(muffle_hz, 2)) if muffle_hz else None
        if getattr(cls, "kind", "bed") == "events":
            peaks = []
            for _ in range(5):
                ev = probe.make_event()
                if mf:
                    ev = mf(ev)
                peaks.append(short_term_lufs(ev).max())
            return float(np.median(peaks))
        x = np.concatenate([probe(10 * SR) for _ in range(4)])
        if mf:
            x = mf(x)
        return integrated_lufs(x[5 * SR:])

    def __call__(self, n):
        dry = np.zeros((n, 2))
        send = np.zeros((n, 2))
        for L in self.layers:
            y = L.stem(n)
            if L.muffle is not None:
                y = L.muffle(y)
            y = y * L.gain
            if L.pan:
                y[:, 0] *= min(1.0, 1.0 - L.pan)
                y[:, 1] *= min(1.0, 1.0 + L.pan)
            dry += y
            send += y * L.send
        out = dry + self.reverb(send) * self.wet_gain
        return self.lp(self.hp(out))

    def describe(self):
        return {
            "seed": self.seed,
            "stems": [{"type": L.type, "label": L.label, "level_lu": round(L.level_lu, 1),
                       "pan": round(L.pan, 2), "params": {k: (round(v, 2) if isinstance(v, float) else v)
                                                          for k, v in L.params.items()}} for L in self.layers],
            "lowpass_hz": round(self.lowpass_hz),
            "highpass_hz": round(self.highpass_hz),
        }
