"""Noise robustness (Phase 6, step 6.10; Exp. 6; TD-56): noise added to the raw record, the drop of a metric against the clean record.

The noise is added to the RAW signal before the whole frozen pipeline (filters, R-peak detector, cycles, phase features), so it also reaches the detector.
It is made here (synthetic, not recordings of the MIT-BIH Noise Stress Test): `baseline` (slow drift, three sinusoids 0.15-0.45 Hz), `muscle` (white Gaussian noise
high-passed above 20 Hz), `mains` (a sinusoid at the mains frequency). The level is set against the variance of the record AS GIVEN (which has its own noise):
SNR = 10 log10(var(signal) / var(noise)) in dB. The noise is the same for every model (a fixed seed per record and kind), so the models see the same signal.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .metrics import MetricFn, _both_classes, _percentile_interval, _prepare
from .metrics import EvaluationError

KINDS = ("baseline", "muscle", "mains")
BASELINE_HZ = (0.15, 0.30, 0.45)
MUSCLE_CUTOFF_HZ = 20.0
MAINS_HZ = 60.0  # MIT-BIH was recorded in the USA


class NoiseError(ValueError):
    """Wrong noise settings."""


def unit_noise(kind: str, n: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    """Noise of zero mean and unit variance."""
    if kind not in KINDS:
        raise NoiseError(f"unknown noise kind {kind!r}; known: {', '.join(KINDS)}")
    if n < 8:
        raise NoiseError("the signal is too short")
    t = np.arange(n) / fs
    if kind == "baseline":
        x = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in BASELINE_HZ)
    elif kind == "mains":
        x = np.sin(2 * np.pi * MAINS_HZ * t + rng.uniform(0, 2 * np.pi))
    else:
        if MUSCLE_CUTOFF_HZ >= fs / 2:
            raise NoiseError("the sampling rate is too low for the muscle noise")
        x = sosfiltfilt(butter(4, MUSCLE_CUTOFF_HZ, btype="highpass", fs=fs, output="sos"), rng.standard_normal(n))
    x = np.asarray(x, dtype=np.float64)
    x -= x.mean()
    sd = float(x.std())
    if sd <= 0:
        raise NoiseError("the noise has no variance")
    return x / sd


def noise_seed(record_id: str, kind: str, seed: int) -> int:
    return zlib.crc32(f"{record_id}|{kind}|{seed}".encode()) & 0x7FFFFFFF


def add_noise(signal, fs: float, kind: str, snr_db: float, record_id: str = "", seed: int = 0) -> np.ndarray:
    """The signal plus noise of the given kind at the given SNR (dB). The variance of the signal is that of the record as given; a flat signal cannot be noised."""
    x = np.asarray(signal, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise NoiseError("the signal has NaN or infinite values")
    power = float(x.var())
    if power <= 0:
        raise NoiseError("the signal has no variance, the SNR is undefined")
    noise = unit_noise(kind, len(x), fs, np.random.default_rng(noise_seed(record_id, kind, seed)))
    return x + noise * np.sqrt(power / 10.0 ** (snr_db / 10.0))


def measured_snr_db(clean, noisy) -> float:
    """SNR of a noisy signal against the clean one, in dB (a check of `add_noise`)."""
    c = np.asarray(clean, dtype=np.float64)
    return float(10.0 * np.log10(c.var() / (np.asarray(noisy, dtype=np.float64) - c).var()))


class DropBootstrap:
    """Interval of `metric(noisy) - metric(clean)` for one model. The cycles of the two conditions differ (the detector finds other R peaks in noise), so the
    two sets are not paired by cycle; records are resampled with replacement, the SAME resample for both. The clean values of a resample are computed once and reused
    for every noisy condition, so the cost is that of the noisy ones. A resample without both classes in one of the two is skipped."""

    def __init__(self, scores, labels, records, n_boot: int, confidence: float, seed: int, record_ids: list[str]):
        if len(record_ids) < 2:
            raise EvaluationError("bootstrap by record needs at least 2 records")
        if n_boot < 10:
            raise EvaluationError("n_boot must be at least 10")
        self.s, self.y, r = _prepare(scores, labels, records)
        self.groups = self._index(r, record_ids)
        self.ids, self.n_boot, self.confidence = list(record_ids), n_boot, confidence
        rng = np.random.default_rng(seed)
        self.picks = [rng.integers(0, len(record_ids), size=len(record_ids)) for _ in range(n_boot)]
        self._clean: dict[str, list[float]] = {}

    @staticmethod
    def _index(r: np.ndarray, ids: list[str]) -> list[np.ndarray]:
        return [np.flatnonzero(r == rec) for rec in ids]

    def _values(self, s, y, groups, metric: MetricFn) -> list[float]:
        out = []
        for pick in self.picks:
            idx = np.concatenate([groups[i] for i in pick])
            if len(idx) == 0 or not _both_classes(y[idx]):
                out.append(float("nan"))
                continue
            out.append(float(metric(s[idx], y[idx])))
        return out

    def difference(self, scores, labels, records, metric: MetricFn, name: str) -> dict:
        """{'diff': noisy - clean on all records, 'low', 'high', 'n_skipped'} or {'diff', 'error'} when no interval can be made."""
        s, y, r = _prepare(scores, labels, records)
        groups = self._index(r, self.ids)
        if name not in self._clean:
            self._clean[name] = self._values(self.s, self.y, self.groups, metric)
        noisy = self._values(s, y, groups, metric)
        diffs = np.array(noisy) - np.array(self._clean[name])
        ok = diffs[np.isfinite(diffs)]
        est = float(metric(s, y) - metric(self.s, self.y))
        if len(ok) < self.n_boot / 2:
            return {"diff": est, "error": f"{self.n_boot - len(ok)} of {self.n_boot} resamples had no result"}
        low, high = _percentile_interval(ok, self.confidence)
        return {"diff": est, "low": low, "high": high, "n_skipped": int(self.n_boot - len(ok))}


@dataclass(frozen=True)
class Condition:
    kind: str  # a noise kind or "clean"
    snr_db: float | None

    @property
    def name(self) -> str:
        return "clean" if self.kind == "clean" else f"{self.kind}_{self.snr_db:g}dB"


def conditions(kinds, levels) -> list[Condition]:
    """The noisy conditions in the order kind, then level from the weakest noise to the strongest."""
    return [Condition(k, float(s)) for k in kinds for s in sorted(levels, reverse=True)]
