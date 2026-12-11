"""Thresholds on the anomaly score (Phase 5, step 5.5, TD-43; SRS 9.7).

A cycle is flagged when its score is at or above the threshold. Four ways to get a threshold:
* fixed        - a value of the configuration;
* statistical  - from the scores of normal cycles only (a percentile, or mean + c * standard deviation);
* validation-based - the threshold with the best F1 on labelled validation cycles (uses labels: the numbers it gives on the same data are optimistic);
* adaptive     - a base threshold scaled by how the first cycles of a record score compared with the normal validation cycles (experimental).
These work on cycles, not on events: false alarms per hour, detection latency, confirmation and hysteresis belong to Phase 6 and 7.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ecg_phase_ai.config import ThresholdConfig


class ThresholdError(ValueError):
    """The scores or labels cannot give a threshold."""


def _finite(scores, name: str, minimum: int = 1) -> np.ndarray:
    x = np.asarray(scores, dtype=np.float64).ravel()
    if len(x) < minimum:
        raise ThresholdError(f"{name}: need at least {minimum} scores, got {len(x)}")
    if not np.isfinite(x).all():
        raise ThresholdError(f"{name}: scores must be finite numbers")
    return x


def fixed_threshold(config: ThresholdConfig) -> float:
    return float(config.fixed_value)


def percentile_threshold(normal_scores, config: ThresholdConfig) -> float:
    return float(np.percentile(_finite(normal_scores, "normal scores", 2), config.percentile))


def mean_std_threshold(normal_scores, config: ThresholdConfig) -> float:
    x = _finite(normal_scores, "normal scores", 2)
    return float(x.mean() + config.std_factor * x.std())


def best_f1_threshold(scores, is_pathology) -> float:
    """The score at which flagging `score >= T` gives the largest F1 (the highest such T if several); needs both classes."""
    s = _finite(scores, "scores", 2)
    y = np.asarray(is_pathology, dtype=bool).ravel()
    if len(y) != len(s):
        raise ThresholdError("scores and labels differ in length")
    if not y.any() or y.all():
        raise ThresholdError("the validation-based threshold needs both normal and pathology cycles")
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    tp, fp = np.cumsum(y_sorted), np.cumsum(~y_sorted)
    last_of_tie = np.r_[s_sorted[1:] != s_sorted[:-1], True]  # a threshold must separate different scores
    f1 = 2 * tp / (tp + fp + y.sum())  # 2TP / (2TP + FP + FN) with FN = P - TP
    f1 = np.where(last_of_tie, f1, -1.0)
    return float(s_sorted[int(np.argmax(f1))])


def adaptive_ratio(record_scores, reference_median: float, config: ThresholdConfig) -> float:
    """Median of the first `adaptive_cycles` scores of a record / median of the normal validation scores, kept within the configured limits.
    Fewer than 5 cycles give no information: the ratio is 1."""
    x = np.asarray(record_scores, dtype=np.float64).ravel()[: config.adaptive_cycles]
    if len(x) < 5 or not np.isfinite(x).all() or not reference_median > 0:
        return 1.0
    return float(np.clip(np.median(x) / reference_median, config.adaptive_min_ratio, config.adaptive_max_ratio))


@dataclass(frozen=True)
class Outcome:
    n: int
    n_pathology: int
    flagged_normal: int
    flagged_pathology: int

    @property
    def recall(self) -> float:
        return self.flagged_pathology / self.n_pathology if self.n_pathology else float("nan")

    @property
    def fpr(self) -> float:
        n_normal = self.n - self.n_pathology
        return self.flagged_normal / n_normal if n_normal else float("nan")

    @property
    def precision(self) -> float:
        flagged = self.flagged_normal + self.flagged_pathology
        return self.flagged_pathology / flagged if flagged else float("nan")

    @property
    def f1(self) -> float:
        denom = 2 * self.flagged_pathology + self.flagged_normal + (self.n_pathology - self.flagged_pathology)
        return 2 * self.flagged_pathology / denom if denom else float("nan")


def apply_threshold(scores, is_pathology, threshold) -> Outcome:
    """Counts of the flagged cycles; `threshold` is a number or an array with one threshold per cycle."""
    s = _finite(scores, "scores")
    y = np.asarray(is_pathology, dtype=bool).ravel()
    t = np.broadcast_to(np.asarray(threshold, dtype=np.float64), s.shape)
    if len(y) != len(s):
        raise ThresholdError("scores and labels differ in length")
    flagged = s >= t
    return Outcome(len(s), int(y.sum()), int((flagged & ~y).sum()), int((flagged & y).sum()))
