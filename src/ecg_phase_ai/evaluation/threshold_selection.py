"""Choice of the threshold method (Phase 6, step 6.4, TD-48).

A threshold is calculated on some records and checked on a record that took no part in the calculation (leave one record out): the numbers are not
optimistic because of the threshold. The early stopping of the models used the normal cycles of the same validation records, so a small optimism is left
(the test split in step 6.7 is the only clean check). The rule of the choice is fixed before the run:
1. methods that need no labels are candidates (fixed, pct, mean+3sd); best-F1 needs labels and is reported as an upper reference only;
2. a candidate is admitted if its median (over models and seeds) share of held-out normal cycles flagged is at most `selection_fpr_cap`;
3. the admitted candidate with the highest median F1 wins; candidates within `selection_f1_tie` of it are tied, and the order pct, mean+3sd, fixed decides;
4. if none is admitted, no method is chosen (the threshold must then be set on the data of the user, R-37).
"""

from __future__ import annotations

import numpy as np

from ecg_phase_ai.config import AppConfig, ThresholdConfig
from ecg_phase_ai.detection.thresholds import (
    ThresholdError,
    apply_threshold,
    best_f1_threshold,
    fixed_threshold,
    mean_std_threshold,
    percentile_threshold,
)
from ecg_phase_ai.evaluation.events import evaluate_record_events, pool_events
from ecg_phase_ai.evaluation.experiments import ScoredRecord
from ecg_phase_ai.evaluation.metrics import EvaluationError

ALL_METHODS = ("fixed", "pct", "mean+3sd", "best-F1")
LABEL_FREE = ("pct", "mean+3sd", "fixed")  # the order is the order of preference when methods are tied


def method_threshold(method: str, calibration: list[ScoredRecord], thresholds: ThresholdConfig) -> float:
    """Threshold of a method from the scored calibration records (clean normal cycles for the statistical ones, all labelled cycles for best-F1)."""
    if method == "fixed":
        return fixed_threshold(thresholds)
    if method == "best-F1":
        s = np.concatenate([r.scores for r in calibration])
        y = np.concatenate([r.label for r in calibration]) == 1
        return best_f1_threshold(s, y)
    normal = np.concatenate([r.scores[r.clean.astype(bool)] for r in calibration])
    if method == "pct":
        return percentile_threshold(normal, thresholds)
    if method == "mean+3sd":
        return mean_std_threshold(normal, thresholds)
    raise EvaluationError(f"unknown threshold method {method!r}")


def held_out_thresholds(records: list[ScoredRecord], method: str, thresholds: ThresholdConfig) -> dict[str, float]:
    """For every record the threshold calculated on all the OTHER records."""
    if len(records) < 2:
        raise EvaluationError("leave one record out needs at least 2 records")
    out = {}
    for i, r in enumerate(records):
        rest = records[:i] + records[i + 1 :]
        try:
            out[r.record] = method_threshold(method, rest, thresholds)
        except (ThresholdError, ValueError) as exc:
            raise EvaluationError(f"threshold {method} without record {r.record}: {exc}") from exc
    return out


def operating_point(records: list[ScoredRecord], th: dict[str, float], method: str, config: AppConfig) -> dict:
    """Pooled cycle metrics and event metrics of the records, each with its own threshold `th[record]`, and the spread of the thresholds."""
    s = np.concatenate([r.scores for r in records])
    y = np.concatenate([r.label for r in records]) == 1
    t = np.concatenate([np.full(len(r.scores), th[r.record]) for r in records])
    o = apply_threshold(s, y, t)
    vals = np.array([th[r.record] for r in records])
    events = pool_events([evaluate_record_events(r.record, r.label, r.r_s, r.rr_next_s, r.known_s, r.scores, th[r.record], config.evaluation) for r in records])
    return {
        "method": method, "n": o.n, "n_pathology": o.n_pathology, "recall": o.recall, "fpr": o.fpr, "precision": o.precision, "f1": o.f1,
        "threshold_mean": float(vals.mean()), "threshold_sd": float(vals.std()), "threshold_min": float(vals.min()), "threshold_max": float(vals.max()),
        "thresholds": th, "events": events,
    }


def evaluate_held_out(records: list[ScoredRecord], method: str, config: AppConfig) -> dict:
    """Pooled cycle metrics and event metrics of the held-out records with the threshold of each from the others, and the spread of those thresholds."""
    return operating_point(records, held_out_thresholds(records, method, config.thresholds), method, config)


def _median(values) -> float:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float("nan")


def select_method(per_model: dict[str, list[dict]], fpr_cap: float, f1_tie: float) -> dict:
    """The rule of the module text. `per_model[method]` is a list with one dict per model and seed holding `fpr` and `f1` of `evaluate_held_out`."""
    rows = {}
    for m, items in per_model.items():
        rows[m] = {"median_fpr": _median([i["fpr"] for i in items]), "median_f1": _median([i["f1"] for i in items]), "median_recall": _median([i["recall"] for i in items]) if items and "recall" in items[0] else float("nan"), "n_models": len(items)}
    admitted = [m for m in LABEL_FREE if m in rows and np.isfinite(rows[m]["median_fpr"]) and rows[m]["median_fpr"] <= fpr_cap]
    for m in rows:
        rows[m]["admitted"] = m in admitted
        rows[m]["label_free"] = m in LABEL_FREE
    if not admitted:
        return {"selected": None, "reason": f"no method without labels keeps the median held-out FPR at or below {fpr_cap}", "methods": rows}
    scored = [m for m in admitted if np.isfinite(rows[m]["median_f1"])]
    if not scored:
        return {"selected": None, "reason": "no admitted method has an F1", "methods": rows}
    best = max(rows[m]["median_f1"] for m in scored)
    tied = [m for m in scored if rows[m]["median_f1"] >= best - f1_tie - 1e-12]
    chosen = next(m for m in LABEL_FREE if m in tied)
    why = f"highest median F1 {best:.3f} among the admitted methods" if tied == [chosen] else f"within {f1_tie} of the best median F1 {best:.3f}: {', '.join(tied)}; preferred by the order {' > '.join(LABEL_FREE)}"
    return {"selected": chosen, "reason": why, "methods": rows}
