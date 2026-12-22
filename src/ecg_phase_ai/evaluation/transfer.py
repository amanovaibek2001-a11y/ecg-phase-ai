"""Helpers of Exp. 2, transfer of a model trained on synthetic ECG to MIT-BIH (Phase 6, step 6.5, TD-49; METHODOLOGY section 13).

The cycle sets are already normalized in amplitude by the calibration profile of their record (the first seconds, `--reference-s`), so a model sees every record
on a common scale. What can still differ is the shape of the normal cycle and the score scale. Two things are calibrated from the first `n_cal` clean normal
cycles that the model can score (the calibration recording of the live system is assumed normal; the labels are used only to pick those cycles):
  threshold - mean + c * sd of the scores of the calibration cycles (a label-free threshold for the record);
  recentre  - the mean of the model's standardizer is replaced by the mean of the calibration cycles (scale and weights stay); the scores are then computed again.
The calibration cycles are removed from the evaluated cycles in EVERY variant, so the variants are judged on the same cycles.
"""

from __future__ import annotations

import numpy as np

from ecg_phase_ai.config import ThresholdConfig
from ecg_phase_ai.detection.thresholds import mean_std_threshold
from ecg_phase_ai.evaluation.experiments import ScoredRecord, score_record
from ecg_phase_ai.evaluation.metrics import EvaluationError
from ecg_phase_ai.features import LABEL_NORMAL, LABEL_PATHOLOGY, normal_train_mask
from ecg_phase_ai.models.base import design_matrix, usable_rows


def calibration_rows(model, cs, n_cal: int) -> np.ndarray:
    """Rows of the first `n_cal` clean normal cycles (in time order) that the model can score; an empty array if there are fewer."""
    pv = model.phase_variant if model.input_variant != "a" else None
    use = usable_rows(cs, model.input_variant, model.phase_variant) & np.isin(cs.label, (LABEL_NORMAL, LABEL_PATHOLOGY)) & normal_train_mask(cs, pv)
    rows = np.flatnonzero(use)
    return rows[:n_cal] if len(rows) >= n_cal else rows[:0]


def split_calibration(sr: ScoredRecord, cal_index: np.ndarray) -> tuple[ScoredRecord, ScoredRecord]:
    """(calibration part, evaluated part) of a scored record by the cycle numbers `cal_index`."""
    is_cal = np.isin(sr.index, cal_index)

    def part(m):
        return ScoredRecord(sr.record, sr.index[m], sr.scores[m], sr.label[m], sr.clean[m], sr.r_s[m], sr.rr_next_s[m], sr.known_s[m])

    return part(is_cal), part(~is_cal)


def score_recentred(model, cs, rows: np.ndarray) -> ScoredRecord | None:
    """Scores with the standardizer mean replaced by the mean of the design rows `rows` (the model is restored afterwards)."""
    if model.standardizer is None or model.standardizer.mean is None:
        raise EvaluationError("the model has no standardizer to recentre")
    old = model.standardizer.mean
    try:
        model.standardizer.mean = design_matrix(cs, rows, model.input_variant, model.phase_variant).mean(axis=0)
        return score_record(model, cs)
    finally:
        model.standardizer.mean = old


def calibrated_pair(model, cs, n_cal: int, n_center: int | None = None):
    """(plain, recentred) scored records split into (calibration, evaluated) parts, or None if the record has too few calibration cycles
    or nothing is left to evaluate. Both variants use the same `n_cal` calibration cycles (they give the threshold and are removed from the
    evaluation); the centre of the recentred variant is the mean of the first `n_center` of them (default: all of them; step 6.5b)."""
    rows = calibration_rows(model, cs, n_cal)
    if len(rows) == 0:
        return None
    if n_center is not None and not 1 <= n_center <= n_cal:
        raise EvaluationError(f"n_center must be between 1 and n_cal={n_cal}, got {n_center}")
    plain = score_record(model, cs)
    if plain is None:
        return None
    cal_index = cs.index[rows]
    rec = score_recentred(model, cs, rows[:n_center] if n_center else rows)
    out = {"plain": split_calibration(plain, cal_index), "recentred": split_calibration(rec, cal_index)}
    if len(out["plain"][1].scores) == 0 or len(out["recentred"][1].scores) == 0:
        return None
    return out


def calibration_threshold(cal: ScoredRecord, thresholds: ThresholdConfig) -> float:
    """mean + c * sd of the scores of the calibration cycles of one record."""
    return mean_std_threshold(cal.scores, thresholds)
