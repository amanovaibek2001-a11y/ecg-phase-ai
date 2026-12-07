"""One synthetic record of a dataset: a "virtual patient" plus injected events (step 2.5; SRS 4.5).

Everything is derived from (master_seed, kind, index): a record can be regenerated alone, and adding
or removing other records never changes it.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace

import numpy as np

from ecg_phase_ai.config import DATASET_KINDS, LEVELS, AppConfig

from .anomalous import AnnotatedEcg, generate_anomalous_ecg
from .artifacts import add_artifacts, add_background_noise
from .ecgsyn import GeneratorError

PATHOLOGY_KINDS = ("mild", "moderate", "severe")


@dataclass(frozen=True)
class RecordProfile:
    """Parameters of one virtual patient (drawn from `dataset.profile`)."""

    heart_rate_bpm: float
    hr_std_bpm: float
    p_amplitude_scale: float
    qrs_amplitude_scale: float
    t_amplitude_scale: float
    width_scale: float
    background_noise_rms: float


@dataclass(frozen=True)
class GeneratedRecord:
    record_id: str
    kind: str  # one of DATASET_KINDS
    index: int
    seed: int
    profile: RecordProfile
    severity: str | None  # level of the injected events; None for normal records
    n_events_requested: int
    annotated: AnnotatedEcg


def record_id(kind: str, index: int) -> str:
    return f"{kind}-{index:04d}"


def record_seed(master_seed: int, kind: str, index: int) -> int:
    """Seed of one record, independent of every other record."""
    if kind not in DATASET_KINDS:
        raise GeneratorError(f"unknown dataset kind {kind!r}; known: {list(DATASET_KINDS)}")
    sequence = np.random.SeedSequence([int(master_seed), zlib.crc32(kind.encode("ascii")), int(index)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def draw_profile(config: AppConfig, rng: np.random.Generator) -> RecordProfile:
    ranges = config.dataset.profile
    values = {name: float(rng.uniform(low, high)) for name, (low, high) in ranges.items()}
    return RecordProfile(**values)


def _with_profile(config: AppConfig, profile: RecordProfile) -> AppConfig:
    generator = replace(
        config.generator,
        heart_rate_bpm=profile.heart_rate_bpm,
        hr_std_bpm=profile.hr_std_bpm,
        p_amplitude_scale=profile.p_amplitude_scale,
        qrs_amplitude_scale=profile.qrs_amplitude_scale,
        t_amplitude_scale=profile.t_amplitude_scale,
        width_scale=profile.width_scale,
    )
    return replace(config, generator=generator)


def _too_crowded(exc: GeneratorError) -> bool:
    text = str(exc)
    return "too short" in text or "no room" in text


def generate_record(
    config: AppConfig,
    kind: str,
    index: int,
    *,
    master_seed: int | None = None,
    duration_s: float | None = None,
) -> GeneratedRecord:
    """Generate record number `index` of the given kind.

    If the drawn number of events does not fit into the record, fewer events are used (down to one);
    the requested number is kept in `n_events_requested` and the log shows what was really injected.
    """
    if kind not in DATASET_KINDS:
        raise GeneratorError(f"unknown dataset kind {kind!r}; known: {list(DATASET_KINDS)}")
    d = config.dataset
    master = d.master_seed if master_seed is None else int(master_seed)
    duration = d.duration_s if duration_s is None else float(duration_s)
    seed = record_seed(master, kind, index)

    rng = np.random.default_rng(np.random.SeedSequence([seed, 11]))
    profile = draw_profile(config, rng)
    cfg = _with_profile(config, profile)

    severity: str | None = None
    requested = 0
    if kind == "normal":
        record = generate_anomalous_ecg(cfg, duration, severity="mild", n_events=0, seed=seed)
    elif kind in PATHOLOGY_KINDS:
        severity = kind
        low, high = d.events_per_record
        requested = int(rng.integers(low, high + 1))
        record = _with_fallback(requested, lambda n: generate_anomalous_ecg(cfg, duration, severity=severity, n_events=n, seed=seed))
    else:  # noise_artifacts: a normal record with artifacts of a level chosen per record
        severity = LEVELS[int(rng.integers(len(LEVELS)))]
        low, high = d.artifacts_per_record
        requested = int(rng.integers(low, high + 1))
        base = generate_anomalous_ecg(cfg, duration, severity=severity, n_events=0, seed=seed)
        record = _with_fallback(requested, lambda n: add_artifacts(cfg, base, severity=severity, n_events=n))

    record = add_background_noise(cfg, record, rms=profile.background_noise_rms, seed=seed)
    return GeneratedRecord(
        record_id=record_id(kind, index),
        kind=kind,
        index=index,
        seed=seed,
        profile=profile,
        severity=severity,
        n_events_requested=requested,
        annotated=record,
    )


def _with_fallback(requested: int, build):
    for n in range(requested, 0, -1):
        try:
            return build(n)
        except GeneratorError as exc:
            if not _too_crowded(exc):
                raise
    raise GeneratorError("the record is too short for even one event; increase dataset.duration_s")
