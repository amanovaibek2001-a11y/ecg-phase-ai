"""Helpers of Exp. 4, the effect of K consecutive cycles and the LSTM and CNN-LSTM autoencoders (Phase 6, step 6.9, TD-55).

A model of K cycles scores a cycle from the window that ENDS at it; a cycle without a complete window gets NaN and is not scored. To compare K = 1, 5, 10
(and the architectures and the inputs) on the SAME cycles, every model is restricted to the cycles that have a complete window of the largest K tested
(the cycles of one input variant are the same for every architecture and seed: a complete window depends on the cycle set only). The share of cycles
left out is reported.
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np

from ecg_phase_ai.features import LABEL_NORMAL, LABEL_PATHOLOGY

from ecg_phase_ai.evaluation.experiments import ScoredRecord, score_record


def _masked(r: ScoredRecord, m: np.ndarray) -> ScoredRecord:
    return ScoredRecord(r.record, *(getattr(r, f.name)[m] for f in fields(r) if f.name != "record"))


def score_windows(model, cs) -> ScoredRecord | None:
    """`score_record` of a model of windows: cycles without a complete window (score NaN) are dropped; None if no labelled cycle is left."""
    rec = score_record(model, cs)
    if rec is None:
        return None
    ok = np.isfinite(rec.scores)
    return _masked(rec, ok) if ok.any() else None


def keep_of(records: list[ScoredRecord]) -> dict[str, np.ndarray]:
    """Cycle numbers per record: the cycles the other models of the comparison are restricted to."""
    return {r.record: r.index.copy() for r in records}


def restrict(records: list[ScoredRecord], keep: dict[str, np.ndarray]) -> list[ScoredRecord]:
    """The cycles of `records` that are in `keep`; a record with none left is dropped."""
    out = []
    for r in records:
        idx = keep.get(r.record)
        if idx is None:
            continue
        m = np.isin(r.index, idx)
        if m.any():
            out.append(_masked(r, m))
    return out


def training_row(meta: dict) -> dict:
    """Epochs, best epoch, whether early stopping ended the training (False: the epoch limit was reached first) and seconds, from the saved metadata."""
    p = meta.get("params") or {}
    return {"epochs_run": p.get("epochs_run"), "best_epoch": p.get("best_epoch"), "stopped_early": p.get("stopped_early"),
            "train_seconds": p.get("train_seconds"), "n_windows": p.get("n_windows"), "n_parameters": p.get("n_parameters")}


def k_useful(roc_verdict: str, pr_verdict: str, fpr_k: float, fpr_1: float) -> dict:
    """The rule of TD-55: K > 1 is called useful only if the gain is shown for ROC-AUC AND PR-AUC (rule of TD-47) and the median share of false cycles
    at the held-out percentile threshold is not higher than at K = 1."""
    gain = roc_verdict == "gain shown" and pr_verdict == "gain shown"
    fpr_ok = bool(np.isfinite(fpr_k) and np.isfinite(fpr_1) and fpr_k <= fpr_1)
    return {"roc_auc_gain_shown": roc_verdict == "gain shown", "pr_auc_gain_shown": pr_verdict == "gain shown", "fpr_not_higher": fpr_ok, "useful": bool(gain and fpr_ok)}


def variant_scores(err: np.ndarray) -> dict[str, np.ndarray]:
    """The three ways to make one score of a window from the errors of its K cycles (n, K): `mean` (the score of Exp. 4), `last` (the error of the last cycle only),
    `max` (the worst cycle of the window)."""
    return {"mean": err.mean(axis=1), "last": err[:, -1], "max": err.max(axis=1)}


def window_labels(wl: np.ndarray) -> dict[str, np.ndarray]:
    """From the labels of the K cycles of every window (n, K; codes of `LABEL_*`, anything else counts as 'not normal and not pathology'):
    `y_last` pathology at the last cycle (the label of Exp. 4), `y_any` pathology in any of the K cycles, `ok_any` every cycle of the window is normal or pathology
    (the windows with an artifact or an unlabelled cycle cannot be judged by the second label), `previous_pathology` a pathological cycle among the first K - 1."""
    wl = np.asarray(wl)
    path = wl == LABEL_PATHOLOGY
    return {"y_last": path[:, -1], "y_any": path.any(axis=1), "ok_any": np.isin(wl, (LABEL_NORMAL, LABEL_PATHOLOGY)).all(axis=1),
            "previous_pathology": path[:, :-1].any(axis=1) if wl.shape[1] > 1 else np.zeros(len(wl), dtype=bool)}

