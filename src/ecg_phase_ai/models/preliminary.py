"""Shared helpers of the scripts that train models and look at them on validation data (Phase 5, steps 5.2 and 5.3).

The numbers are PRELIMINARY CHECKS (ROC-AUC and PR-AUC of normal against pathology windows; artifacts left out), not experimental results.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ecg_phase_ai.features import LABEL_NORMAL, LABEL_PATHOLOGY, load_cycle_set, normal_train_mask

from .base import AnomalyModel, usable_rows


def load_sets(directory, ids):
    return [load_cycle_set(directory, rid) for rid in ids]


def train_items(sets, input_variant, phase_variant, uses_input=True):
    """`(set, rows)` of the clean normal cycles of the sets (rows with phase features covered for the inputs B and C)."""
    pv = phase_variant if (uses_input and input_variant != "a") else None
    return [(cs, np.flatnonzero(normal_train_mask(cs, pv))) for cs in sets]


def evaluate_preliminary(model: AnomalyModel, sets):
    """(n rows, share of pathology, ROC-AUC, PR-AUC) on the windows labelled normal or pathology."""
    scores, y = [], []
    for cs in sets:
        use = usable_rows(cs, model.input_variant, model.phase_variant) & np.isin(cs.label, (LABEL_NORMAL, LABEL_PATHOLOGY))
        rows = np.flatnonzero(use)
        if len(rows):
            scores.append(model.score(cs, rows))
            y.append(cs.label[rows] == LABEL_PATHOLOGY)
    if not scores:
        return 0, float("nan"), float("nan"), float("nan")
    s, y = np.concatenate(scores), np.concatenate(y)
    if y.all() or not y.any():
        return len(y), float(y.mean()), float("nan"), float("nan")
    return len(y), float(y.mean()), float(roc_auc_score(y, s)), float(average_precision_score(y, s))
