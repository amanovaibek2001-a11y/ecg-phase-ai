"""Pathological anomalies injected into a beat plan (step 2.3; SRS 4.2).

An anomaly changes the two "knobs" of the model for chosen beats: the RR interval (when the beat
comes) and the morphology (amplitudes and widths of the P, Q, R, S, T events), or shifts the ST
segment. The labels therefore follow exactly from what was changed.

The anomalies are STYLIZED: they resemble classes of disturbances but are not clinical
arrhythmias, and the levels (mild / moderate / severe) are not clinical grades.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ecg_phase_ai.config import AnomalyConfig

from .ecgsyn import GeneratorError, Morphology

RR_CHANGE = "rr_change"
PREMATURE_BEAT = "premature_beat"
QRS_AMPLITUDE = "qrs_amplitude"
QRS_MORPHOLOGY = "qrs_morphology"
ST_CHANGE = "st_change"
MISSING_COMPONENT = "missing_component"
PATHOLOGY_TYPES = (RR_CHANGE, PREMATURE_BEAT, QRS_AMPLITUDE, QRS_MORPHOLOGY, ST_CHANGE, MISSING_COMPONENT)


@dataclass
class BeatPlan:
    """Per-beat knobs of a record; anomalies modify it in place."""

    rr: np.ndarray  # rr[k] = interval R_k -> R_(k+1), seconds
    morphs: list[Morphology]
    st_shift: np.ndarray  # ST displacement per beat, output units


def draw_length(rng: np.random.Generator, config: AnomalyConfig, anomaly_type: str) -> int:
    """Number of beats of an episode (1 for a premature beat)."""
    if anomaly_type == PREMATURE_BEAT:
        return 1
    low, high = getattr(config, anomaly_type)["episode_beats"]
    return int(rng.integers(low, high + 1))


def _coin(rng: np.random.Generator) -> bool:
    return int(rng.integers(2)) == 0


def apply_anomaly(
    plan: BeatPlan,
    rng: np.random.Generator,
    config: AnomalyConfig,
    anomaly_type: str,
    severity: str,
    first: int,
    last: int,
) -> dict[str, Any]:
    """Inject one anomaly into beats first..last (inclusive); returns its parameters for the log.

    The number of random draws does not depend on `severity`, so the same seed gives the same
    placement and directions at every level.
    """
    if anomaly_type not in PATHOLOGY_TYPES:
        raise GeneratorError(f"unknown anomaly type {anomaly_type!r}; known: {list(PATHOLOGY_TYPES)}")
    block = getattr(config, anomaly_type)
    sl = slice(first, last + 1)

    if anomaly_type == RR_CHANGE:
        direction = "faster" if _coin(rng) else "slower"
        factor = float(block[direction][severity])
        plan.rr[sl] *= factor
        return {"direction": direction, "rr_factor": factor}

    if anomaly_type == PREMATURE_BEAT:
        if first != last or first < 1:
            raise GeneratorError("a premature beat is a single beat that needs a preceding beat")
        coupling = float(block["coupling"][severity])
        width = float(block["qrs_width"][severity])
        p_scale = float(block["p_scale"][severity])
        t_scale = float(block["t_scale"][severity])
        before, after = float(plan.rr[first - 1]), float(plan.rr[first])
        plan.rr[first - 1] = coupling * before
        plan.rr[first] = before + after - plan.rr[first - 1]  # full compensatory pause: next R is not moved
        plan.morphs[first] = plan.morphs[first].modified(
            a_mult=(p_scale, 1 / width**2, 1 / width**2, 1 / width**2, t_scale),
            b_mult=(1.0, width, width, width, 1.0),
            theta_mult=(1.0, width, 1.0, width, 1.0),
        )
        return {
            "coupling": coupling,
            "qrs_width": width,
            "p_scale": p_scale,
            "t_scale": t_scale,
            "rr_before_s": float(plan.rr[first - 1]),
            "rr_after_s": float(plan.rr[first]),
        }

    if anomaly_type == QRS_AMPLITUDE:
        direction = "down" if _coin(rng) else "up"
        factor = float(block[direction][severity])
        for k in range(first, last + 1):
            plan.morphs[k] = plan.morphs[k].modified(a_mult=(1.0, factor, factor, factor, 1.0))
        return {"direction": direction, "amplitude_factor": factor}

    if anomaly_type == QRS_MORPHOLOGY:
        width = float(block["width"][severity])
        # A wider QRS: Q, R, S are widened by `width` and Q, S move apart by the same factor, so the QRS lasts
        # `width` times longer; amplitudes are divided by width^2 (peak ~ a * b^2), which keeps the R height.
        for k in range(first, last + 1):
            plan.morphs[k] = plan.morphs[k].modified(
                a_mult=(1.0, 1 / width**2, 1 / width**2, 1 / width**2, 1.0),
                b_mult=(1.0, width, width, width, 1.0),
                theta_mult=(1.0, width, 1.0, width, 1.0),
            )
        return {"qrs_width": width}

    if anomaly_type == ST_CHANGE:
        sign = 1.0 if _coin(rng) else -1.0
        shift = sign * float(block["shift"][severity])
        plan.st_shift[sl] = shift
        return {"direction": "up" if sign > 0 else "down", "st_shift": shift}

    # MISSING_COMPONENT
    component = "P" if _coin(rng) else "T"
    scale = float(block["scale"][severity])
    mult = [1.0] * 5
    mult[0 if component == "P" else 4] = scale
    for k in range(first, last + 1):
        plan.morphs[k] = plan.morphs[k].modified(a_mult=tuple(mult))
    return {"component": component, "amplitude_factor": scale}
