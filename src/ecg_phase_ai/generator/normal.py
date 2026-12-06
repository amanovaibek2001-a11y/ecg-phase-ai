"""Normal rhythm: constant (step 2.1) or with RR variability (step 2.2)."""

from __future__ import annotations

import math

import numpy as np

from ecg_phase_ai.config import AppConfig

from .ecgsyn import EcgSimulation, GeneratorError, Morphology, simulate_ecg
from .rhythm import rr_plan


def constant_rr_plan(heart_rate_bpm: float, duration_s: float) -> np.ndarray:
    """RR intervals of a perfectly regular rhythm that cover at least `duration_s`."""
    if not (math.isfinite(heart_rate_bpm) and heart_rate_bpm > 0):
        raise GeneratorError(f"heart rate must be > 0, got {heart_rate_bpm!r}")
    if not (math.isfinite(duration_s) and duration_s > 0):
        raise GeneratorError(f"duration must be > 0, got {duration_s!r}")
    n_beats = int(math.ceil(duration_s * heart_rate_bpm / 60.0)) + 1
    return np.full(n_beats, 60.0 / heart_rate_bpm)


PLAN_MARGIN = 1.6  # the RR plan is generated longer than the record: anomalies may shorten the beats
PLAN_PAD_S = 30.0


def build_plan(config: AppConfig, duration_s: float, hr: float, std: float, seed: int) -> np.ndarray:
    """Long RR plan of a record; the prefix of the plan does not depend on the requested duration."""
    g = config.generator
    return rr_plan(
        seed,
        duration_s * PLAN_MARGIN + PLAN_PAD_S,
        hr,
        std,
        lf_hz=g.hrv_lf_hz,
        hf_hz=g.hrv_hf_hz,
        lf_sigma_hz=g.hrv_lf_sigma_hz,
        hf_sigma_hz=g.hrv_hf_sigma_hz,
        lf_hf_ratio=g.hrv_lf_hf_ratio,
    )


def cover_prefix(rr: np.ndarray, duration_s: float) -> np.ndarray:
    """Shortest prefix of the plan whose record is at least `duration_s` long (with a safety margin)."""
    cumulative = np.cumsum(rr)
    target = duration_s + float(rr.max())
    n = int(np.searchsorted(cumulative, target)) + 1
    if n > len(rr):
        raise GeneratorError("the RR plan is too short for the requested duration")
    return rr[:n]


def generate_normal_ecg(
    config: AppConfig,
    duration_s: float,
    heart_rate_bpm: float | None = None,
    *,
    seed: int | None = None,
    hr_std_bpm: float | None = None,
) -> EcgSimulation:
    """Normal ECG of exactly `duration_s` seconds, parameters from configs/generator.yaml.

    `seed` (default: system.seed) fixes the RR variability: the same seed gives the same signal.
    """
    g = config.generator
    hr = g.heart_rate_bpm if heart_rate_bpm is None else heart_rate_bpm
    std = g.hr_std_bpm if hr_std_bpm is None else hr_std_bpm
    seed = config.system.seed if seed is None else seed
    fs = config.signal.sampling_rate_hz

    plan = cover_prefix(build_plan(config, duration_s, hr, std, seed), duration_s)
    morphology = Morphology.default(
        hr,
        p_scale=g.p_amplitude_scale,
        qrs_scale=g.qrs_amplitude_scale,
        t_scale=g.t_amplitude_scale,
        width_scale=g.width_scale,
    )
    simulation = simulate_ecg(
        plan,
        morphology,
        fs=fs,
        internal_factor=g.internal_factor,
        warmup_s=g.warmup_s,
        r_amplitude=g.r_amplitude,
        reference_morphology=Morphology.default(hr),
        reference_rr_s=60.0 / hr,
    )
    return simulation.crop(int(round(duration_s * fs)))
