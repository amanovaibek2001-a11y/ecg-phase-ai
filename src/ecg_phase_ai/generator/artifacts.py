"""Technical artifacts and noise with ground-truth labels (step 2.4; SRS 4.2, 6.4).

An artifact is NOT an anomaly of the heart: it is labelled `kind = artifact` and belongs to the
signal-quality channel (SIGNAL QUALITY ERROR), not to the positive class (TD-06).

Artifacts are added to the finished signal, in the time domain, inside labelled episodes that do
not overlap each other or the pathological events (a free margin is kept around every event):

    baseline_wander  slow sinusoidal drift
    powerline        sinusoidal mains interference (50 or 60 Hz)
    muscle_noise     band-limited random noise (EMG)
    dropout          signal lost: flat line
    saturation       clipping at +-limit

Additive artifacts fade in and out with a short raised-cosine ramp; outside the labelled episode
the signal is not touched. All values are STYLIZED.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Sequence

import numpy as np

from ecg_phase_ai.config import LEVELS, AppConfig

from .anomalous import AnnotatedEcg, generate_anomalous_ecg
from .ecgsyn import GeneratorError
from .labels import InjectedEvent, build_labels

BASELINE_WANDER = "baseline_wander"
POWERLINE = "powerline"
MUSCLE_NOISE = "muscle_noise"
DROPOUT = "dropout"
SATURATION = "saturation"
ARTIFACT_TYPES = (BASELINE_WANDER, POWERLINE, MUSCLE_NOISE, DROPOUT, SATURATION)

_RAMP_S = 0.5


def _taper(n: int, fs: float) -> np.ndarray:
    """Window of length n: 1 inside, raised-cosine ramps of up to 0.5 s at both ends."""
    window = np.ones(n)
    ramp = min(int(_RAMP_S * fs), n // 2)
    if ramp > 0:
        edge = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp))
        window[:ramp] = edge
        window[n - ramp :] = edge[::-1]
    return window


def _free_intervals(low: float, high: float, occupied: list[tuple[float, float]], margin: float) -> list[tuple[float, float]]:
    """Parts of [low, high] that are at least `margin` away from every occupied interval."""
    blocked = sorted((a - margin, b + margin) for a, b in occupied)
    free, cursor = [], low
    for a, b in blocked:
        if a > cursor:
            free.append((cursor, min(a, high)))
        cursor = max(cursor, b)
        if cursor >= high:
            break
    if cursor < high:
        free.append((cursor, high))
    return [(a, b) for a, b in free if b > a]


def _choose_start(rng: np.random.Generator, free: list[tuple[float, float]], duration: float) -> float | None:
    """Uniform start time among all positions where an episode of `duration` fits; one random draw."""
    u = float(rng.random())
    candidates = [(a, b - a - duration) for a, b in free if b - a >= duration]
    if not candidates:
        return None
    total = sum(room for _, room in candidates)
    if total <= 0.0:
        return candidates[0][0]
    target = u * total
    for a, room in candidates:
        if target < room:
            return a + target
        target -= room
    return candidates[-1][0]


def _apply(
    signal: np.ndarray,
    sl: slice,
    fs: float,
    rng: np.random.Generator,
    config: AppConfig,
    artifact_type: str,
    severity: str,
) -> dict[str, Any]:
    """Change signal[sl] in place and return the parameters for the log."""
    block = getattr(config.artifacts, artifact_type)
    n = sl.stop - sl.start
    t = np.arange(n) / fs
    window = _taper(n, fs)

    if artifact_type == BASELINE_WANDER:
        low, high = block["frequency_hz"]
        frequency = float(rng.uniform(low, high))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        amplitude = float(block["amplitude"][severity])
        signal[sl] += amplitude * window * np.sin(2.0 * math.pi * frequency * t + phase)
        return {"frequency_hz": frequency, "amplitude": amplitude}

    if artifact_type == POWERLINE:
        mains = float(config.artifacts.powerline_hz)
        if mains >= fs / 2.0:
            raise GeneratorError(f"powerline_hz = {mains} Hz is not below the Nyquist frequency {fs / 2.0} Hz")
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        amplitude = float(block["amplitude"][severity])
        signal[sl] += amplitude * window * np.sin(2.0 * math.pi * mains * t + phase)
        return {"frequency_hz": mains, "amplitude": amplitude}

    if artifact_type == MUSCLE_NOISE:
        low, high = block["band_hz"]
        if high >= fs / 2.0:
            raise GeneratorError(f"muscle_noise.band_hz = {[low, high]} must stay below the Nyquist frequency {fs / 2.0} Hz")
        rms = float(block["rms"][severity])
        spectrum = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1.0 / fs)
        spectrum[(f < low) | (f > high)] = 0.0
        noise = np.fft.irfft(spectrum, n=n)
        noise = noise / noise.std()
        signal[sl] += rms * window * noise
        return {"rms": rms, "band_hz": [float(low), float(high)]}

    if artifact_type == DROPOUT:
        signal[sl] = 0.0
        return {"duration_s": n / fs}

    # SATURATION
    limit = float(block["limit"][severity])
    signal[sl] = np.clip(signal[sl], -limit, limit)
    return {"limit": limit}


def _episode_duration(rng: np.random.Generator, config: AppConfig, artifact_type: str, severity: str) -> float:
    u = float(rng.random())  # always drawn, so the number of random draws does not depend on severity
    block = getattr(config.artifacts, artifact_type)
    if artifact_type == DROPOUT:
        return float(block["duration_s"][severity])
    low, high = block["episode_s"]
    return float(low + u * (high - low))


def add_artifacts(
    config: AppConfig,
    record: AnnotatedEcg,
    *,
    severity: str,
    n_events: int = 3,
    types: Sequence[str] | None = None,
    seed: int | None = None,
) -> AnnotatedEcg:
    """Add `n_events` labelled artifact episodes of one severity to a record.

    Pathological events of the record keep their labels; artifact events get the next event ids.
    Artifacts never overlap pathological events or each other (a margin of `artifacts.margin_s`
    is kept) and respect `anomalies.min_normal_start_s` and `anomalies.tail_s`.
    """
    if severity not in LEVELS:
        raise GeneratorError(f"severity must be one of {list(LEVELS)}, got {severity!r}")
    if int(n_events) != n_events or n_events < 0:
        raise GeneratorError(f"n_events must be an integer >= 0, got {n_events!r}")
    chosen = tuple(ARTIFACT_TYPES if types is None else types)
    unknown = [t for t in chosen if t not in ARTIFACT_TYPES]
    if unknown or (n_events > 0 and not chosen):
        raise GeneratorError(f"unknown or empty artifact types {unknown or list(chosen)}; known: {list(ARTIFACT_TYPES)}")
    if n_events == 0:
        return record

    seed = record.seed if seed is None else int(seed)
    fs = record.fs
    total_s = len(record.signal) / fs
    low = config.anomalies.min_normal_start_s
    high = total_s - config.anomalies.tail_s
    margin = config.artifacts.margin_s

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3]))
    signal = record.signal.copy()
    occupied = [(e.start_s, e.end_s) for e in record.events]
    events = list(record.events)
    next_id = max((e.event_id for e in events), default=0) + 1

    for _ in range(n_events):
        artifact_type = chosen[int(rng.integers(len(chosen)))]
        duration = _episode_duration(rng, config, artifact_type, severity)
        free = _free_intervals(low, high, occupied, margin)
        start_s = _choose_start(rng, free, duration)
        if start_s is None:
            raise GeneratorError(
                f"no room for a {duration:.1f} s '{artifact_type}' artifact: the record is too short or too full; "
                "lengthen it or reduce the number of events"
            )
        start = int(round(start_s * fs))
        end = min(start + max(1, int(round(duration * fs))), len(signal))
        params = _apply(signal, slice(start, end), fs, rng, config, artifact_type, severity)
        occupied.append((start / fs, end / fs))
        events.append(
            InjectedEvent(
                event_id=next_id,
                kind="artifact",
                anomaly_type=artifact_type,
                severity=severity,
                first_beat=None,
                last_beat=None,
                start_sample=start,
                end_sample=end,
                start_s=start / fs,
                end_s=end / fs,
                params=params,
            )
        )
        next_id += 1

    return replace(
        record,
        simulation=replace(record.simulation, signal=signal),
        labels=build_labels(len(signal), events),
        events=tuple(events),
    )


def add_background_noise(config: AppConfig, record: AnnotatedEcg, rms: float | None = None, seed: int | None = None) -> AnnotatedEcg:
    """Continuous white Gaussian noise over the whole record (SRS 4.3 'noise level'); labels are unchanged.

    `rms` defaults to `artifacts.background_noise_rms`; 0 returns the record as it is.
    """
    level = config.artifacts.background_noise_rms if rms is None else float(rms)
    if not (math.isfinite(level) and level >= 0.0):
        raise GeneratorError(f"noise rms must be >= 0, got {level!r}")
    if level == 0.0:
        return record
    seed = record.seed if seed is None else int(seed)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 4]))
    noisy = record.signal + rng.normal(0.0, level, size=len(record.signal))
    return replace(record, simulation=replace(record.simulation, signal=noisy), background_noise_rms=level)


def generate_artifact_ecg(
    config: AppConfig,
    duration_s: float,
    *,
    severity: str,
    n_events: int = 3,
    types: Sequence[str] | None = None,
    heart_rate_bpm: float | None = None,
    hr_std_bpm: float | None = None,
    seed: int | None = None,
) -> AnnotatedEcg:
    """A normal record (no pathology) with artifact episodes: the 'Noise and Artifacts' kind of record."""
    base = generate_anomalous_ecg(
        config, duration_s, severity=severity, n_events=0, heart_rate_bpm=heart_rate_bpm, hr_std_bpm=hr_std_bpm, seed=seed
    )
    return add_artifacts(config, base, severity=severity, n_events=n_events, types=types)
