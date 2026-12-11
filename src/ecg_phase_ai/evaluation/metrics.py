"""Cycle-level metrics and bootstrap by record (Phase 6, step 6.1, TD-45; METHODOLOGY section 12).

A cycle is "positive" when it is a pathology (strict label rule, TD-28). Scores are anomaly scores: a higher score means "less like normal".
Confidence intervals resample whole RECORDS, not cycles: cycles of one record are not independent (same patient, same electrode),
so resampling cycles would give intervals that are too narrow. With few records (MIT-BIH val has 8) the intervals are wide, and that is the honest answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ecg_phase_ai.detection.thresholds import apply_threshold


class EvaluationError(ValueError):
    """The scores, labels or record ids cannot be evaluated."""


MetricFn = Callable[[np.ndarray, np.ndarray], float]


def _prepare(scores, labels, records=None):
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    if len(s) != len(y):
        raise EvaluationError("scores and labels differ in length")
    if len(s) == 0:
        raise EvaluationError("no cycles to evaluate")
    if not np.isfinite(s).all():
        raise EvaluationError("scores must be finite numbers")
    r = None
    if records is not None:
        r = np.asarray(records).ravel()
        if len(r) != len(s):
            raise EvaluationError("record ids and scores differ in length")
    return s, y, r


def _both_classes(y: np.ndarray) -> bool:
    return bool(y.any() and not y.all())


def roc_auc(scores, labels) -> float:
    """ROC-AUC of 'pathology versus normal'; NaN if only one class is present."""
    s, y, _ = _prepare(scores, labels)
    return float(roc_auc_score(y, s)) if _both_classes(y) else float("nan")


def pr_auc(scores, labels) -> float:
    """Average precision (area under the precision-recall curve); NaN if there is no pathology cycle.
    It depends on the share of pathology cycles, so it is always reported with that share."""
    s, y, _ = _prepare(scores, labels)
    return float(average_precision_score(y, s)) if y.any() else float("nan")


def recall_at(threshold: float) -> MetricFn:
    """Metric function: the share of pathology cycles with score >= threshold."""
    return lambda scores, labels: apply_threshold(scores, labels, threshold).recall


def f1_at(threshold: float) -> MetricFn:
    return lambda scores, labels: apply_threshold(scores, labels, threshold).f1


def cycle_metrics(scores, labels, threshold: float | None = None) -> dict:
    """Metrics on cycles. Without a threshold: counts, share of pathology, ROC-AUC, PR-AUC.
    With one: also recall, FPR, precision, F1 and accuracy (accuracy next to the share of pathology: with a skewed share it misleads)."""
    s, y, _ = _prepare(scores, labels)
    out = {
        "n": len(s),
        "n_pathology": int(y.sum()),
        "pathology_share": float(y.mean()),
        "roc_auc": roc_auc(s, y),
        "pr_auc": pr_auc(s, y),
    }
    if threshold is not None:
        o = apply_threshold(s, y, threshold)
        n_normal = o.n - o.n_pathology
        out.update(
            threshold=float(threshold),
            recall=o.recall,
            fpr=o.fpr,
            precision=o.precision,
            f1=o.f1,
            accuracy=(o.flagged_pathology + (n_normal - o.flagged_normal)) / o.n,
        )
    return out


def per_record_metrics(scores, labels, records, threshold: float | None = None) -> list[dict]:
    """One row of `cycle_metrics` per record, in order of first appearance. A record with one class gives NaN AUC (not an error)."""
    s, y, r = _prepare(scores, labels, records)
    rows = []
    for rec in dict.fromkeys(r.tolist()):
        m = r == rec
        rows.append({"record": rec, **cycle_metrics(s[m], y[m], threshold)})
    return rows


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float  # the metric on all records
    low: float  # lower end of the percentile interval
    high: float
    n_records: int
    n_resamples: int  # resamples that gave a number
    n_skipped: int  # resamples without both classes (the metric is undefined there)
    confidence: float


def _record_index(records) -> list[np.ndarray]:
    r = np.asarray(records).ravel()
    return [np.flatnonzero(r == rec) for rec in dict.fromkeys(r.tolist())]


def _percentile_interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    a = (1.0 - confidence) / 2.0
    return float(np.quantile(values, a)), float(np.quantile(values, 1.0 - a))


def _check_bootstrap_args(n_boot: int, confidence: float, n_records: int):
    if n_records < 2:
        raise EvaluationError("bootstrap by record needs at least 2 records")
    if n_boot < 10:
        raise EvaluationError("n_boot must be at least 10")
    if not 0.5 <= confidence < 1.0:
        raise EvaluationError("confidence must be in [0.5, 1)")


def bootstrap_by_record(
    scores, labels, records, metric: MetricFn, n_boot: int = 2000, confidence: float = 0.95, seed: int = 0
) -> BootstrapResult:
    """Percentile bootstrap interval of `metric(scores, labels)`, resampling records with replacement.
    A resample without both classes is skipped and counted (`n_skipped`); if more than half are skipped the interval is not trusted and an error is raised."""
    s, y, r = _prepare(scores, labels, records)
    groups = _record_index(r)
    _check_bootstrap_args(n_boot, confidence, len(groups))
    est = float(metric(s, y))
    rng = np.random.default_rng(seed)
    values, skipped = [], 0
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        if not _both_classes(y[idx]):
            skipped += 1
            continue
        v = float(metric(s[idx], y[idx]))
        if np.isfinite(v):
            values.append(v)
        else:
            skipped += 1
    if len(values) < n_boot / 2:
        raise EvaluationError(f"{skipped} of {n_boot} resamples had no result (too few records with pathology); the interval is not reliable")
    low, high = _percentile_interval(np.asarray(values), confidence)
    return BootstrapResult(est, low, high, len(groups), len(values), skipped, confidence)


def paired_bootstrap_difference(
    scores_a, scores_b, labels, records, metric: MetricFn, n_boot: int = 2000, confidence: float = 0.95, seed: int = 0
) -> BootstrapResult:
    """Interval of `metric(A) - metric(B)` on the SAME cycles with the SAME resampled records (a paired comparison, e.g. input C against input A).
    If the interval excludes 0 the difference is larger than the variation between records; if it includes 0, no difference is shown
    (that is not proof that there is none). It does not include the variation between training seeds: that is reported separately."""
    sa, y, r = _prepare(scores_a, labels, records)
    sb, _, _ = _prepare(scores_b, labels, records)
    if len(sa) != len(sb):
        raise EvaluationError("the two score arrays differ in length")
    groups = _record_index(r)
    _check_bootstrap_args(n_boot, confidence, len(groups))
    est = float(metric(sa, y) - metric(sb, y))
    rng = np.random.default_rng(seed)
    values, skipped = [], 0
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        if not _both_classes(y[idx]):
            skipped += 1
            continue
        v = float(metric(sa[idx], y[idx]) - metric(sb[idx], y[idx]))
        if np.isfinite(v):
            values.append(v)
        else:
            skipped += 1
    if len(values) < n_boot / 2:
        raise EvaluationError(f"{skipped} of {n_boot} resamples had no result (too few records with pathology); the interval is not reliable")
    low, high = _percentile_interval(np.asarray(values), confidence)
    return BootstrapResult(est, low, high, len(groups), len(values), skipped, confidence)
