"""Helpers of Exp. 3 (Phase 6, step 6.3): lining models up on common cycles, the paired comparison, the rule over seeds."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ecg_phase_ai.config import EvaluationConfig
from ecg_phase_ai.evaluation import EvaluationError, ScoredRecord, align, compare_pair, score_record, seed_verdict, spread

CFG = EvaluationConfig(bootstrap_n=200)


def _rec(name, index, scores, label):
    n = len(index)
    return ScoredRecord(name, np.asarray(index), np.asarray(scores, dtype=float), np.asarray(label), np.asarray(label) == 0, np.arange(n, dtype=float), np.ones(n), np.arange(n) + 0.5)


def test_align_keeps_only_cycles_both_models_score_and_lines_them_up():
    a = [_rec("r1", [0, 1, 2, 3], [0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1])]
    b = [_rec("r1", [1, 2, 3, 4], [0.3, 0.7, 0.6, 0.5], [0, 1, 1, 0]), _rec("r2", [0], [0.1], [0])]
    sa, sb, y, rec = align(a, b)
    assert list(sa) == [0.2, 0.9, 0.8] and list(sb) == [0.3, 0.7, 0.6] and list(y) == [0, 1, 1] and set(rec) == {"r1"}


def test_align_refuses_disagreeing_labels_and_no_overlap():
    a = [_rec("r1", [0, 1], [0.1, 0.2], [0, 1])]
    with pytest.raises(EvaluationError, match="disagree"):
        align(a, [_rec("r1", [0, 1], [0.1, 0.2], [0, 0])])
    with pytest.raises(EvaluationError, match="in common"):
        align(a, [_rec("r1", [5, 6], [0.1, 0.2], [0, 1])])
    with pytest.raises(EvaluationError, match="in common"):
        align(a, [_rec("other", [0, 1], [0.1, 0.2], [0, 1])])


def _records(signal, seed, n_records=8, per=80):
    rng = np.random.default_rng(seed)
    recs_a, recs_c = [], []
    for k in range(n_records):
        y = (rng.random(per) < 0.3).astype(int)
        idx = np.arange(per)
        noise = rng.normal(0, 1, per)
        recs_a.append(_rec(f"r{k}", idx, noise + 0.2 * y, y))
        recs_c.append(_rec(f"r{k}", idx, noise + signal * y, y))
    return recs_a, recs_c


def test_compare_pair_finds_a_clear_gain_and_gives_the_numbers():
    a, c = _records(signal=3.0, seed=1)
    r = compare_pair(c, a, CFG)
    assert r["n_records"] == 8 and r["n_common"] == 640
    m = r["roc_auc"]
    assert m["diff"] == pytest.approx(m["a"] - m["b"]) and m["diff"] > 0.2 and m["low"] > 0 and m["a"] > m["b"]
    assert r["pr_auc"]["diff"] > 0


def test_compare_pair_of_equal_models_has_zero_difference():
    a, _ = _records(signal=0.2, seed=2)
    r = compare_pair(a, a, CFG)
    assert r["roc_auc"]["diff"] == 0.0 and r["roc_auc"]["low"] == 0.0 and r["roc_auc"]["high"] == 0.0


def test_compare_pair_keeps_the_point_values_when_no_interval_can_be_made():
    a = [_rec("only", [0, 1, 2, 3], [0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1])]
    r = compare_pair(a, a, CFG)  # one record: no bootstrap
    assert "error" in r["roc_auc"] and r["roc_auc"]["a"] == 1.0 and "low" not in r["roc_auc"]


def _rows(lows_highs):
    return [{"diff": (lo + hi) / 2, "low": lo, "high": hi} for lo, hi in lows_highs]


def test_seed_rule_four_of_five_is_a_shown_gain():
    pos, zero = (0.01, 0.05), (-0.02, 0.03)
    assert seed_verdict(_rows([pos] * 4 + [zero]), 0.8)["verdict"] == "gain shown"
    v = seed_verdict(_rows([pos] * 3 + [zero] * 2), 0.8)
    assert v["verdict"] == "not shown" and v["needed"] == 4 and v["n_gain"] == 3


def test_seed_rule_loss_mixed_signs_and_missing_intervals():
    neg = (-0.05, -0.01)
    assert seed_verdict(_rows([neg] * 5), 0.8)["verdict"] == "loss shown"
    assert seed_verdict(_rows([(0.01, 0.05)] * 2 + [neg] * 2 + [(-0.01, 0.01)]), 0.8)["verdict"] == "not shown"
    rows = _rows([(0.01, 0.05)] * 4) + [{"diff": 0.02, "error": "x"}]
    v = seed_verdict(rows, 0.8)
    assert v["verdict"] == "gain shown" and v["n_no_interval"] == 1
    assert seed_verdict(_rows([(0.01, 0.05)]), 0.8)["needed"] == 1  # one seed (the baselines): the single interval decides
    with pytest.raises(EvaluationError):
        seed_verdict([], 0.8)


def test_spread_leaves_nan_out_and_counts_it():
    s = spread([0.8, 0.9, float("nan")])
    assert s["mean"] == pytest.approx(0.85) and s["min"] == 0.8 and s["max"] == 0.9 and s["n"] == 2 and s["n_nan"] == 1
    assert spread([float("nan")])["n"] == 0


def test_score_record_scores_usable_labelled_cycles_only():
    n = 6
    cs = SimpleNamespace(
        record_id="x", fs=100.0, index=np.arange(n), r_sample=np.arange(n) * 100, rr_next=np.full(n, 100), complete_at=np.arange(n) * 100 + 60,
        window_ok=np.array([1, 1, 1, 1, 0, 1], dtype=bool), label=np.array([0, 1, 2, 0, 0, 3]), covered={"v1": np.array([1, 1, 1, 0, 1, 1], dtype=bool)},
    )

    class Model:
        input_variant, phase_variant = "c", "v1"

        def score(self, cs_, rows):
            return rows.astype(float) * 10

    r = score_record(Model(), cs)
    # usable: window ok and covered -> 0, 1, 2, 5; labelled normal or pathology -> 0, 1 (cycle 2 is an artifact, 5 is unlabelled)
    assert list(r.index) == [0, 1] and list(r.scores) == [0.0, 10.0] and list(r.label) == [0, 1] and list(r.clean) == [True, False]
    assert list(r.known_s) == [0.6, 1.6] and list(r.rr_next_s) == [1.0, 1.0]

    class NoCycles(Model):
        input_variant = "a"

    cs.label[:] = 2
    assert score_record(NoCycles(), cs) is None
