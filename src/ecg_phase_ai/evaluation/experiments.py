"""Helpers of Exp. 3, the comparison of the inputs A (raw ECG), B (phase features) and C (both) (Phase 6, step 6.3, TD-47; METHODOLOGY section 11).

Two models are compared on the SAME cycles: A can score a cycle that B and C cannot (their phase features must be covered), so the comparison uses
only the cycles both models can score, and says how many that is. A difference is "shown" only by the rule fixed before the run (TD-47):
the paired bootstrap interval over records excludes 0 with the same sign in at least `seed_agreement` of the seeds (4 of 5). Otherwise it is "not shown",
which is not the same as "shown to be absent".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ecg_phase_ai.config import EvaluationConfig
from ecg_phase_ai.evaluation.metrics import EvaluationError, paired_bootstrap_difference, pr_auc, roc_auc
from ecg_phase_ai.features import LABEL_NORMAL, LABEL_PATHOLOGY, normal_train_mask
from ecg_phase_ai.models.base import usable_rows

METRICS = {"roc_auc": roc_auc, "pr_auc": pr_auc}


@dataclass
class ScoredRecord:
    """Scores of the cycles of one record that a model can score and that are labelled normal or pathology (artifacts and unlabelled are left out), in time order."""

    record: str
    index: np.ndarray  # cycle number in the record (CycleSet.index): the key that lines two models up
    scores: np.ndarray
    label: np.ndarray  # 0 normal, 1 pathology
    clean: np.ndarray  # clean normal cycle (the cycles that calibrate a threshold)
    r_s: np.ndarray
    rr_next_s: np.ndarray
    known_s: np.ndarray  # when the cycle is known (complete_at)


def score_record(model, cs) -> ScoredRecord | None:
    """Scores of a cycle set; None if the model can score none of its labelled cycles."""
    pv = model.phase_variant if model.input_variant != "a" else None
    use = usable_rows(cs, model.input_variant, model.phase_variant) & np.isin(cs.label, (LABEL_NORMAL, LABEL_PATHOLOGY))
    rows = np.flatnonzero(use)
    if len(rows) == 0:
        return None
    return ScoredRecord(
        cs.record_id, cs.index[rows].copy(), np.asarray(model.score(cs, rows), dtype=np.float64), (cs.label[rows] == LABEL_PATHOLOGY).astype(int),
        normal_train_mask(cs, pv)[rows], cs.r_sample[rows] / cs.fs, cs.rr_next[rows] / cs.fs, cs.complete_at[rows] / cs.fs,
    )


def align(a: list[ScoredRecord], b: list[ScoredRecord]):
    """(scores of a, scores of b, labels, record ids) on the cycles scored by both, per record in the order of a. The labels must agree."""
    by_b = {x.record: x for x in b}
    sa, sb, y, rec = [], [], [], []
    for x in a:
        z = by_b.get(x.record)
        if z is None:
            continue
        common, ia, ib = np.intersect1d(x.index, z.index, return_indices=True)
        if len(common) == 0:
            continue
        if not np.array_equal(x.label[ia], z.label[ib]):
            raise EvaluationError(f"record {x.record}: the two models disagree on the labels of the same cycles")
        sa.append(x.scores[ia])
        sb.append(z.scores[ib])
        y.append(x.label[ia])
        rec.append(np.full(len(common), x.record))
    if not sa:
        raise EvaluationError("the two models have no cycle in common")
    return np.concatenate(sa), np.concatenate(sb), np.concatenate(y), np.concatenate(rec)


def compare_pair(a: list[ScoredRecord], b: list[ScoredRecord], config: EvaluationConfig, seed_offset: int = 0) -> dict:
    """Each model and their paired difference (a - b) on the common cycles, for ROC-AUC and PR-AUC. If an interval cannot be made (too few
    records with both classes) the metric has an `error` text instead of an interval; the point values are still given."""
    sa, sb, y, rec = align(a, b)
    out = {"n_common": int(len(y)), "n_pathology_common": int(y.sum()), "n_records": int(len(set(rec.tolist())))}
    for name, fn in METRICS.items():
        row = {"a": fn(sa, y), "b": fn(sb, y), "diff": fn(sa, y) - fn(sb, y)}
        try:
            res = paired_bootstrap_difference(sa, sb, y, rec, fn, n_boot=config.bootstrap_n, confidence=config.confidence, seed=config.bootstrap_seed + seed_offset)
            row.update(low=res.low, high=res.high, n_skipped=res.n_skipped)
        except EvaluationError as exc:
            row["error"] = str(exc)
        out[name] = row
    return out


def seed_verdict(rows: list[dict], agreement: float) -> dict:
    """The rule of TD-47 on the per-seed rows of one metric (each with `diff`, `low`, `high`; a row with `error` counts as "no interval").
    gain shown: the interval is above 0 in at least ceil(agreement * n) seeds; loss shown: below 0 in as many; otherwise not shown."""
    n = len(rows)
    if n == 0:
        raise EvaluationError("no seeds to judge")
    need = math.ceil(agreement * n - 1e-9)
    gain = sum(1 for r in rows if "low" in r and r["low"] > 0)
    loss = sum(1 for r in rows if "high" in r and r["high"] < 0)
    diffs = np.array([r["diff"] for r in rows], dtype=np.float64)
    verdict = "gain shown" if gain >= need else "loss shown" if loss >= need else "not shown"
    return {"n_seeds": n, "needed": need, "n_gain": gain, "n_loss": loss, "n_no_interval": sum(1 for r in rows if "error" in r), "verdict": verdict,
            "mean_diff": float(diffs.mean()), "min_diff": float(diffs.min()), "max_diff": float(diffs.max())}


def spread(values) -> dict:
    """Mean and range over seeds (NaN values are left out and counted)."""
    v = np.asarray(values, dtype=np.float64)
    ok = v[np.isfinite(v)]
    if len(ok) == 0:
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0, "n_nan": int(len(v))}
    return {"mean": float(ok.mean()), "min": float(ok.min()), "max": float(ok.max()), "n": int(len(ok)), "n_nan": int(len(v) - len(ok))}
