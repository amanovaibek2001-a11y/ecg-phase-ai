"""Detection by the type of the own beat (step 6.6b, TD-52)."""

from types import SimpleNamespace

import numpy as np
import pytest

from ecg_phase_ai.evaluation import ScoredRecord, beat_type_rows, beat_verdict, own_symbols
from ecg_phase_ai.evaluation.beat_types import group_masks
from ecg_phase_ai.evaluation.metrics import EvaluationError


def record(name, symbols, scores, labels):
    n = len(symbols)
    idx = np.arange(n)
    cs = SimpleNamespace(index=idx, symbol=np.array(symbols, dtype="U2"))
    sr = ScoredRecord(name, idx.copy(), np.array(scores, dtype=float), np.array(labels), np.array(labels) == 0, np.arange(n) * 1.0, np.ones(n), np.arange(n) * 1.0)
    return sr, cs


def test_verdict_rule():
    assert beat_verdict(10, 0.99, 1.0) == "too few"
    assert beat_verdict(50, 0.95, 0.8) == "detected"
    assert beat_verdict(50, 0.95, 0.3) == "not detected"  # ranked well but mostly under the threshold
    assert beat_verdict(50, 0.70, 0.9) == "not detected"
    assert beat_verdict(50, float("nan"), 0.9) == "not detected"


def test_own_symbols_follow_the_cycle_numbers():
    cs = SimpleNamespace(index=np.array([4, 6, 8]), symbol=np.array(["N", "V", "L"], dtype="U2"))
    sr = ScoredRecord("r", np.array([8, 4]), np.zeros(2), np.zeros(2, int), np.ones(2, bool), np.zeros(2), np.ones(2), np.zeros(2))
    assert list(own_symbols(sr, cs)) == ["L", "N"]


def test_groups_hold_every_type_but_n_and_the_nonblock_group():
    masks = group_masks(np.array(["N", "L", "R", "V", "A", "", "V"], dtype="U2"))
    assert set(masks) == {"L", "R", "V", "A", "nonblock"}
    assert masks["nonblock"].sum() == 3 and masks["V"].sum() == 2


def test_a_well_separated_type_is_detected_and_a_hidden_one_is_not():
    rng = np.random.default_rng(0)
    sym = ["N"] * 200 + ["V"] * 40 + ["A"] * 40
    sc = np.concatenate([rng.uniform(0.0, 0.5, 200), rng.uniform(2.0, 3.0, 40), rng.uniform(0.0, 0.5, 40)])
    lab = [0] * 200 + [1] * 80
    sr, cs = record("r1", sym, sc, lab)
    sr2, cs2 = record("r2", sym, sc, lab)
    rows = beat_type_rows([sr, sr2], [cs, cs2], {"r1": 1.0, "r2": 1.0})
    assert rows["types"]["V"]["verdict"] == "detected" and rows["types"]["V"]["roc_auc"] == pytest.approx(1.0) and rows["types"]["V"]["flagged"] == 1.0
    assert rows["types"]["A"]["verdict"] == "not detected" and rows["types"]["A"]["flagged"] == 0.0
    assert rows["reference"]["n"] == 400 and rows["reference"]["flagged"] == 0.0
    assert rows["types"]["nonblock"]["n"] == 160 and rows["per_record"]["V"]["r1"]["n"] == 40


def test_few_cycles_give_no_conclusion():
    sym = ["N"] * 100 + ["F"] * 5
    sr, cs = record("r", sym, [0.1] * 100 + [5.0] * 5, [0] * 100 + [1] * 5)
    assert beat_type_rows([sr], [cs], {"r": 1.0})["types"]["F"]["verdict"] == "too few"


def test_no_reference_is_an_error():
    sr, cs = record("r", ["V", "V"], [1.0, 2.0], [1, 1])
    with pytest.raises(EvaluationError):
        beat_type_rows([sr], [cs], {"r": 1.0})


def test_bootstrap_interval_over_records():
    rng = np.random.default_rng(1)
    recs, sets, th = [], [], {}
    for k in range(4):
        sym = ["N"] * 80 + ["V"] * 20
        sc = np.concatenate([rng.uniform(0, 1, 80), rng.uniform(0.5, 2, 20)])
        sr, cs = record(f"r{k}", sym, sc, [0] * 80 + [1] * 20)
        recs.append(sr)
        sets.append(cs)
        th[f"r{k}"] = 1.0
    t = beat_type_rows(recs, sets, th, bootstrap_n=50)["types"]["V"]
    assert t["roc_auc_low"] <= t["roc_auc"] <= t["roc_auc_high"]
