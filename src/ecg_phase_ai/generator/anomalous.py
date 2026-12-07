"""Records with injected pathological anomalies and ground-truth labels (step 2.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ecg_phase_ai.config import LEVELS, AppConfig

from .anomalies import PATHOLOGY_TYPES, BeatPlan, apply_anomaly, draw_length
from .ecgsyn import RR_MAX_S, RR_MIN_S, EcgSimulation, GeneratorError, Morphology, simulate_ecg
from .labels import InjectedEvent, Labels, build_labels
from .normal import build_plan, cover_prefix


@dataclass(frozen=True)
class AnnotatedEcg:
    """Signal + ground truth. `events` is the injection log (SRS 4.2, 23.3)."""

    simulation: EcgSimulation
    labels: Labels
    events: tuple[InjectedEvent, ...]
    seed: int
    severity: str
    background_noise_rms: float = 0.0  # continuous noise over the whole record (not an event)

    @property
    def signal(self) -> np.ndarray:
        return self.simulation.signal

    @property
    def fs(self) -> float:
        return self.simulation.fs


def _r_times(rr: np.ndarray) -> np.ndarray:
    """R_k for k = 0 .. n-1 (the interval before R_0 equals rr[0])."""
    return rr[0] / 2.0 + np.concatenate(([0.0], np.cumsum(rr)[:-1]))


def _first_allowed_beat(rr: np.ndarray, min_normal_start_s: float) -> int:
    """First beat whose cycle starts at or after `min_normal_start_s` (and is not beat 0)."""
    r = _r_times(rr)
    bounds = r[1:] - rr[:-1] / 2.0  # bounds[k-1] = cycle start of beat k
    k = int(np.searchsorted(bounds, min_normal_start_s)) + 1
    return max(1, k)


def generate_anomalous_ecg(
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
    """ECG of `duration_s` seconds with `n_events` injected pathological anomalies of one severity.

    With n_events = 0 the result equals `generate_normal_ecg` with the same arguments and seed.
    The same seed gives the same record, placement, directions and labels.
    """
    if severity not in LEVELS:
        raise GeneratorError(f"severity must be one of {list(LEVELS)}, got {severity!r}")
    if int(n_events) != n_events or n_events < 0:
        raise GeneratorError(f"n_events must be an integer >= 0, got {n_events!r}")
    chosen = tuple(PATHOLOGY_TYPES if types is None else types)
    unknown = [t for t in chosen if t not in PATHOLOGY_TYPES]
    if unknown or (n_events > 0 and not chosen):
        raise GeneratorError(f"unknown or empty anomaly types {unknown or list(chosen)}; known: {list(PATHOLOGY_TYPES)}")

    g, a = config.generator, config.anomalies
    hr = g.heart_rate_bpm if heart_rate_bpm is None else heart_rate_bpm
    std = g.hr_std_bpm if hr_std_bpm is None else hr_std_bpm
    seed = config.system.seed if seed is None else seed
    fs = config.signal.sampling_rate_hz

    base_morph = Morphology.default(
        hr,
        p_scale=g.p_amplitude_scale,
        qrs_scale=g.qrs_amplitude_scale,
        t_scale=g.t_amplitude_scale,
        width_scale=g.width_scale,
    )
    rr = build_plan(config, duration_s, hr, std, seed)
    plan = BeatPlan(rr=rr.copy(), morphs=[base_morph] * len(rr), st_shift=np.zeros(len(rr)))

    # --- placement: sequential, severity-independent random draws ---
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2]))
    gap_min, gap_max = a.gap_beats
    position = _first_allowed_beat(rr, a.min_normal_start_s) + int(rng.integers(0, gap_max + 1))
    placed: list[tuple[str, int, int, dict]] = []
    for _ in range(n_events):
        anomaly_type = chosen[int(rng.integers(len(chosen)))]
        length = draw_length(rng, a, anomaly_type)
        first, last = position, position + length - 1
        if last + 2 >= len(plan.rr):
            raise GeneratorError("the record is too short for the requested number of events")
        params = apply_anomaly(plan, rng, a, anomaly_type, severity, first, last)
        placed.append((anomaly_type, first, last, params))
        position = last + 1 + int(rng.integers(gap_min, gap_max + 1))

    if plan.rr.min() < RR_MIN_S or plan.rr.max() > RR_MAX_S:
        raise GeneratorError("injected anomalies push RR intervals out of the allowed range")

    # --- the last event must end early enough (normal tail) ---
    if placed:
        last_beat = placed[-1][2]
        r = _r_times(plan.rr)
        end_s = float(r[last_beat] + plan.rr[last_beat] / 2.0)
        if end_s > duration_s - a.tail_s:
            raise GeneratorError(
                f"the record is too short: {n_events} events end at {end_s:.1f} s, "
                f"but must end before {duration_s - a.tail_s:.1f} s; lengthen the record or reduce n_events"
            )

    prefix = cover_prefix(plan.rr, duration_s)
    n = len(prefix)
    simulation = simulate_ecg(
        prefix,
        plan.morphs[:n],
        fs=fs,
        internal_factor=g.internal_factor,
        warmup_s=g.warmup_s,
        r_amplitude=g.r_amplitude,
        reference_morphology=Morphology.default(hr),
        reference_rr_s=60.0 / hr,
        st_shift=plan.st_shift[:n] if np.any(plan.st_shift[:n] != 0.0) else None,
    )

    bounds = simulation.beat_bounds_s
    events = []
    for index, (anomaly_type, first, last, params) in enumerate(placed, start=1):
        start_s, end_s = float(bounds[first]), float(bounds[last + 1])
        events.append(
            InjectedEvent(
                event_id=index,
                kind="pathology",
                anomaly_type=anomaly_type,
                severity=severity,
                first_beat=first,
                last_beat=last,
                start_sample=int(round(start_s * fs)),
                end_sample=int(round(end_s * fs)),
                start_s=start_s,
                end_s=end_s,
                params=params,
            )
        )

    simulation = simulation.crop(int(round(duration_s * fs)))
    return AnnotatedEcg(
        simulation=simulation,
        labels=build_labels(len(simulation.signal), events),
        events=tuple(events),
        seed=int(seed),
        severity=severity,
    )
