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

    plan = rr_plan(
        seed,
        duration_s,
        hr,
        std,
        lf_hz=g.hrv_lf_hz,
        hf_hz=g.hrv_hf_hz,
        lf_sigma_hz=g.hrv_lf_sigma_hz,
        hf_sigma_hz=g.hrv_hf_sigma_hz,
        lf_hf_ratio=g.hrv_lf_hf_ratio,
    )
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
    )
    return simulation.crop(int(round(duration_s * fs)))
