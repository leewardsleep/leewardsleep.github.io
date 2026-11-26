"""Quality check for a rendered soundscape: loudness, peaks, event jumps, clicks,
spectrum and a spectrogram picture.

    python tools/analyze_audio.py out/file.flac --png out/file_report.png
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.dsp import SR, integrated_lufs, true_peak_db  # noqa: E402
from engine.mix import short_term_lufs  # noqa: E402


def load(path, seconds=None):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path)]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-f", "f32le", "-ac", "2", "-ar", str(SR), "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2).astype(np.float64)


def click_score(x):
    """Largest isolated sample jump vs the local level (high = audible click)."""
    hp = signal.sosfilt(signal.butter(4, 8000, "high", fs=SR, output="sos"), x.mean(axis=1))
    env = np.sqrt(np.maximum(signal.sosfilt(signal.butter(2, 20, "low", fs=SR, output="sos"), hp ** 2), 0)) + 1e-9
    return float(np.max(np.abs(hp[SR:]) / env[SR:]))


def analyze(x):
    st = short_term_lufs(x)
    f, p = signal.welch(x.mean(axis=1), SR, nperseg=8192)
    band = lambda lo, hi: 10 * np.log10(p[(f >= lo) & (f < hi)].mean() + 1e-20)
    ref = band(200, 2000)
    return {
        "seconds": round(len(x) / SR, 1),
        "integrated_lufs": round(integrated_lufs(x), 2),
        "true_peak_dbtp": round(true_peak_db(x), 2),
        "short_term_lufs_median": round(float(np.median(st)), 2),
        "short_term_max_minus_median_lu": round(float(st.max() - np.median(st)), 2),
        "short_term_min_minus_median_lu": round(float(st.min() - np.median(st)), 2),
        "stereo_correlation": round(float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), 3),
        "dc_offset": round(float(np.abs(x.mean(axis=0)).max()), 6),
        "band_db_vs_200_2k": {
            "30-80Hz": round(band(30, 80) - ref, 1), "80-200Hz": round(band(80, 200) - ref, 1),
            "2-5kHz": round(band(2000, 5000) - ref, 1), "5-8kHz": round(band(5000, 8000) - ref, 1),
            "8-12kHz": round(band(8000, 12000) - ref, 1), "12-20kHz": round(band(12000, 20000) - ref, 1)},
        "click_score": round(click_score(x), 1),
    }, st, (f, p)


def plot(x, st, fp, png, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [2.2, 1, 1]})
    mono = x.mean(axis=1)
    f, t, S = signal.spectrogram(mono, SR, nperseg=4096, noverlap=2048)
    ax[0].pcolormesh(t, f, 10 * np.log10(S + 1e-14), shading="auto", cmap="magma", vmin=-130, vmax=-50)
    ax[0].set_ylim(20, 12000)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Hz")
    ax[0].set_title(f"Spectrogram {title}")
    ax[1].plot(np.arange(len(st)), st, lw=1)
    ax[1].axhline(np.median(st), color="gray", ls="--", lw=0.8)
    ax[1].set_ylabel("short-term LUFS")
    ax[1].set_xlabel("seconds")
    f2, p2 = fp
    ax[2].semilogx(f2[1:], 10 * np.log10(p2[1:] + 1e-20))
    ax[2].set_xlim(20, 20000)
    ax[2].set_ylabel("dB")
    ax[2].set_xlabel("Hz (long-term spectrum)")
    ax[2].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(png, dpi=80)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--png")
    ap.add_argument("--seconds", type=float)
    a = ap.parse_args()
    x = load(a.path, a.seconds)
    rep, st, fp = analyze(x)
    print(json.dumps(rep, indent=2))
    if a.png:
        plot(x, st, fp, a.png, Path(a.path).name)
