"""Metrics and bootstrap by record (Phase 6, step 6.1)."""

from __future__ import annotations

import numpy as np
import pytest

from ecg_phase_ai.evaluation import (
    EvaluationError,
    bootstrap_by_record,
    cycle_metrics,
    f1_at,
    paired_bootstrap_difference,
    per_record_metrics,
    pr_auc,
    recall_at,
    roc_auc,
)


def _records(n_records=8, per=60, shift=2.0, seed=0, pos_rate=0.3):
    rng = np.random.default_rng(seed)
    scores, labels, recs = [], [], []
    for k in range(n_records):
        y = rng.random(per) < pos_rate
        s = rng.normal(0, 1, per) + shift * y
        scores.append(s)
        labels.append(y)
        recs.append(np.full(per, f"r{k}"))
    return np.concatenate(scores), np.concatenate(labels), np.concatenate(recs)


def test_auc_perfect_and_reversed():
    y = [0, 0, 0, 1, 1]
    assert roc_auc([0.1, 0.2, 0.3, 0.8, 0.9], y) == 1.0
    assert roc_auc([0.9, 0.8, 0.7, 0.2, 0.1], y) == 0.0


def test_auc_by_hand():
    # pairs (pathology, normal): 0.8>0.3 yes, 0.8>0.5 yes, 0.4>0.3 yes, 0.4>0.5 no -> 3/4
    assert roc_auc([0.3, 0.5, 0.8, 0.4], [0, 0, 1, 1]) == pytest.approx(0.75)


def test_pr_auc_by_hand():
    # ranking by score: pos, neg, pos -> precision at the two positives 1/1 and 2/3; average precision = (1 + 2/3) / 2
    assert pr_auc([0.9, 0.8, 0.7], [1, 0, 1]) == pytest.approx((1 + 2 / 3) / 2)


def test_one_class_gives_nan_not_an_error():
    assert np.isnan(roc_auc([0.1, 0.2], [0, 0]))
    assert np.isnan(pr_auc([0.1, 0.2], [0, 0]))


def test_cycle_metrics_with_threshold_by_hand():
    s = [0.1, 0.2, 0.6, 0.7, 0.9, 0.3]
    y = [0, 0, 0, 1, 1, 1]
    m = cycle_metrics(s, y, threshold=0.5)
    # flagged: 0.6 (normal), 0.7 and 0.9 (pathology); missed: 0.3
    assert m["n"] == 6 and m["n_pathology"] == 3 and m["pathology_share"] == 0.5
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(1 / 3)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert "recall" not in cycle_metrics(s, y)


def test_metric_functions_for_the_bootstrap():
    s, y = [0.1, 0.9, 0.8, 0.2], [0, 1, 1, 0]
    assert recall_at(0.5)(s, y) == 1.0
    assert f1_at(0.5)(s, y) == 1.0


@pytest.mark.parametrize("scores,labels", [([1.0, 2.0], [0]), ([], []), ([1.0, np.nan], [0, 1]), ([1.0, np.inf], [0, 1])])
def test_bad_input_is_refused(scores, labels):
    with pytest.raises(EvaluationError):
        cycle_metrics(scores, labels)


def test_per_record_rows_and_single_class_record():
    s = [0.1, 0.9, 0.2, 0.3]
    y = [0, 1, 0, 0]
    rows = per_record_metrics(s, y, ["a", "a", "b", "b"], threshold=0.5)
    assert [r["record"] for r in rows] == ["a", "b"]
    assert rows[0]["roc_auc"] == 1.0
    assert np.isnan(rows[1]["roc_auc"]) and rows[1]["n_pathology"] == 0


def test_record_ids_must_match():
    with pytest.raises(EvaluationError):
        per_record_metrics([0.1, 0.2], [0, 1], ["a"])


def test_bootstrap_is_deterministic_and_seed_dependent():
    s, y, r = _records()
    a = bootstrap_by_record(s, y, r, roc_auc, n_boot=200, seed=1)
    b = bootstrap_by_record(s, y, r, roc_auc, n_boot=200, seed=1)
    c = bootstrap_by_record(s, y, r, roc_auc, n_boot=200, seed=2)
    assert (a.low, a.high) == (b.low, b.high)
    assert (a.low, a.high) != (c.low, c.high)


def test_bootstrap_interval_contains_the_estimate_and_is_ordered():
    s, y, r = _records()
    res = bootstrap_by_record(s, y, r, roc_auc, n_boot=300, seed=0)
    assert res.low <= res.estimate <= res.high
    assert res.n_records == 8 and res.n_resamples + res.n_skipped == 300 and res.confidence == 0.95


def test_more_records_give_a_narrower_interval():
    s8, y8, r8 = _records(n_records=4, seed=3)
    s32, y32, r32 = _records(n_records=32, seed=3)
    w8 = bootstrap_by_record(s8, y8, r8, roc_auc, n_boot=400, seed=0)
    w32 = bootstrap_by_record(s32, y32, r32, roc_auc, n_boot=400, seed=0)
    assert (w32.high - w32.low) < (w8.high - w8.low)


def test_resampling_is_by_record_not_by_cycle():
    # two records with opposite behaviour: record 'good' separates classes, record 'bad' reverses them.
    # Resampling records can give only 'good' x2, 'bad' x2 or a mix, so the AUC takes few distinct values (1.0, 0.0 or a mix); cycle resampling would give a narrow band around 0.5.
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 100).astype(bool)
    good = y * 1.0 + rng.normal(0, 0.1, 200)
    bad = -(y * 1.0) + rng.normal(0, 0.1, 200)
    s = np.concatenate([good, bad])
    yy = np.concatenate([y, y])
    r = np.array(["good"] * 200 + ["bad"] * 200)
    res = bootstrap_by_record(s, yy, r, roc_auc, n_boot=400, seed=0)
    assert res.high - res.low > 0.8


def test_bootstrap_needs_two_records_and_enough_resamples():
    s, y, r = _records(n_records=1)
    with pytest.raises(EvaluationError):
        bootstrap_by_record(s, y, r, roc_auc)
    s, y, r = _records()
    with pytest.raises(EvaluationError):
        bootstrap_by_record(s, y, r, roc_auc, n_boot=5)
    with pytest.raises(EvaluationError):
        bootstrap_by_record(s, y, r, roc_auc, confidence=1.0)


def test_bootstrap_refuses_when_the_metric_has_no_result_in_most_resamples():
    s, y, r = _records()
    with pytest.raises(EvaluationError, match="not reliable"):
        bootstrap_by_record(s, y, r, lambda a, b: float("nan"), n_boot=50, seed=0)


def test_resamples_without_both_classes_are_counted():
    # 3 records, only one holds pathology: about (2/3)^3 = 30% of resamples miss it and are skipped, not turned into numbers
    rng = np.random.default_rng(0)
    s = rng.normal(size=30)
    y = np.zeros(30, dtype=bool)
    y[:5] = True
    r = np.repeat(["a", "b", "c"], 10)
    res = bootstrap_by_record(s, y, r, roc_auc, n_boot=400, seed=0)
    assert 60 < res.n_skipped < 200 and res.n_resamples + res.n_skipped == 400


def test_paired_difference_identical_scores_is_zero():
    s, y, r = _records()
    res = paired_bootstrap_difference(s, s, y, r, roc_auc, n_boot=200, seed=0)
    assert res.estimate == 0.0 and res.low == 0.0 and res.high == 0.0


def test_paired_difference_detects_a_clear_gain():
    s_good, y, r = _records(shift=3.0, seed=5)
    rng = np.random.default_rng(9)
    s_bad = rng.normal(size=len(y))  # no signal
    res = paired_bootstrap_difference(s_good, s_bad, y, r, roc_auc, n_boot=300, seed=0)
    assert res.estimate > 0.3 and res.low > 0.0


def test_paired_difference_of_two_noisy_copies_includes_zero():
    s, y, r = _records(seed=7)
    rng = np.random.default_rng(1)
    a = s + rng.normal(0, 0.05, len(s))
    b = s + rng.normal(0, 0.05, len(s))
    res = paired_bootstrap_difference(a, b, y, r, roc_auc, n_boot=300, seed=0)
    assert res.low <= 0.0 <= res.high


def test_paired_difference_checks_lengths():
    s, y, r = _records()
    with pytest.raises(EvaluationError):
        paired_bootstrap_difference(s, s[:-1], y, r, roc_auc)
