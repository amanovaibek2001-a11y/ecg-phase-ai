"""Statistics of the detected beats inside a time window (step 3.6, D2).

They describe how plausible a series of detected R peaks is: the beat rate, the shortest and the longest RR
interval, the longest stretch without a beat, the spread of the R amplitudes. A window full of noise "beats" or
a window with a dropout looks different from a clean one. Irregular rhythm (premature beats, pauses) and a change
of the QRS amplitude are findings the model has to detect, not quality problems; deciding which of these numbers
may be used as a quality flag is done on measured data (METHODOLOGY 5.4), not here.

Amplitudes are given already divided by the reference amplitude (`FrozenNormalizer.scale`).
"""

from __future__ import annotations

import numpy as np

FEATURES = ("rate_bpm", "rr_min_s", "rr_max_s", "longest_gap_s", "rr_cv", "amp_ratio", "amp_mad_rel")
MIN_BEATS = 4  # fewer beats: the spread of RR and of amplitudes is not computed (NaN)


def peak_amplitudes(signal, beat_samples, fs: float, half_window_s: float = 0.05) -> np.ndarray:
    """Largest |value| of `signal` within +-half_window_s of every beat (the filtered signal has no baseline offset)."""
    signal = np.asarray(signal, dtype=np.float64)
    beats = np.asarray(beat_samples, dtype=int)
    half = max(int(round(half_window_s * fs)), 1)
    out = np.empty(len(beats))
    for i, b in enumerate(beats):
        lo, hi = max(b - half, 0), min(b + half + 1, len(signal))
        out[i] = np.max(np.abs(signal[lo:hi])) if hi > lo else np.nan
    return out


def beat_window_features(beat_samples, amplitudes, start: int, stop: int, fs: float) -> dict[str, float]:
    """Features of the beats with start <= position < stop (`beat_samples` increasing, `amplitudes` of the same length)."""
    beats = np.asarray(beat_samples, dtype=float)
    amps = np.asarray(amplitudes, dtype=float)
    if beats.shape != amps.shape or beats.ndim != 1:
        raise ValueError("beat_samples and amplitudes must be one-dimensional arrays of the same length")
    if stop <= start or not (np.isfinite(fs) and fs > 0):
        raise ValueError("an empty window or a wrong sampling rate")
    if len(beats) > 1 and np.any(np.diff(beats) <= 0):
        raise ValueError("beat_samples must be increasing")
    inside = (beats >= start) & (beats < stop)
    beats, amps = beats[inside], amps[inside]
    nan = float("nan")
    out = {name: nan for name in FEATURES}
    duration = (stop - start) / fs
    out["rate_bpm"] = 60.0 * len(beats) / duration
    edges = np.concatenate(([start], beats, [stop]))
    out["longest_gap_s"] = float(np.max(np.diff(edges))) / fs
    if len(beats) >= 2:
        rr = np.diff(beats) / fs
        out["rr_min_s"], out["rr_max_s"] = float(rr.min()), float(rr.max())
    if len(beats) >= MIN_BEATS:
        rr = np.diff(beats) / fs
        out["rr_cv"] = float(rr.std() / rr.mean())
        median = float(np.median(amps))
        if median > 0 and np.all(np.isfinite(amps)) and amps.min() > 0:
            out["amp_ratio"] = float(amps.max() / amps.min())
            out["amp_mad_rel"] = float(1.4826 * np.median(np.abs(amps - median)) / median)
    return out
