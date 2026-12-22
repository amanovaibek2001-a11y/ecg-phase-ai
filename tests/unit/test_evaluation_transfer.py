"""Helpers of Exp. 2 (Phase 6, step 6.5, TD-49): calibration cycles, recentring and the threshold from the calibration."""

from types import SimpleNamespace

import numpy as np
import pytest

from ecg_phase_ai.config import load_config
from ecg_phase_ai.evaluation import ScoredRecord, calibrated_pair, calibration_rows, calibration_threshold, score_recentred, split_calibration
from ecg_phase_ai.evaluation import transfer as tr
from ecg_phase_ai.evaluation.metrics import EvaluationError
from ecg_phase_ai.features import LABEL_NORMAL, LABEL_PATHOLOGY


def make_cs(n=30, path_from=20):
    label = np.full(n, LABEL_NORMAL)
    label[path_from:] = LABEL_PATHOLOGY
    return SimpleNamespace(record_id="r1", index=np.arange(n) + 100, label=label, x=np.arange(n, dtype=float)[:, None] * np.ones((1, 3)))


class FakeModel:
    input_variant, phase_variant = "a", "v1"

    def __init__(self):
        self.standardizer = SimpleNamespace(mean=np.zeros(3))

    def score(self, cs, rows):
        return np.abs(cs.x[rows] - self.standardizer.mean).sum(axis=1)


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(tr, "usable_rows", lambda cs, iv, pv: np.ones(len(cs.label), dtype=bool))
    monkeypatch.setattr(tr, "normal_train_mask", lambda cs, pv: cs.label == LABEL_NORMAL)
    monkeypatch.setattr(tr, "design_matrix", lambda cs, rows, iv, pv: cs.x[rows])

    def fake_score_record(model, cs):
        rows = np.arange(len(cs.label))
        s = model.score(cs, rows)
        return ScoredRecord(cs.record_id, cs.index[rows], s, (cs.label == LABEL_PATHOLOGY).astype(int), cs.label == LABEL_NORMAL,
                            rows * 1.0, np.ones(len(rows)), rows * 1.0 + 0.5)

    monkeypatch.setattr(tr, "score_record", fake_score_record)


def test_calibration_rows_are_the_first_clean_normal_cycles(patched):
    cs = make_cs()
    assert list(calibration_rows(FakeModel(), cs, 5)) == [0, 1, 2, 3, 4]


def test_calibration_rows_empty_when_too_few(patched):
    assert len(calibration_rows(FakeModel(), make_cs(n=30, path_from=4), 5)) == 0


def test_split_calibration_partitions_by_cycle_number(patched):
    cs = make_cs()
    sr = tr.score_record(FakeModel(), cs)
    cal, ev = split_calibration(sr, cs.index[:5])
    assert list(cal.index) == list(range(100, 105)) and len(ev.scores) == 25 and len(cal.scores) == 5
    assert not np.isin(ev.index, cal.index).any()


def test_recentring_uses_the_calibration_mean_and_restores_the_model(patched):
    cs, model = make_cs(), FakeModel()
    rows = np.arange(5)  # cycles 0..4: mean 2 in every column
    sr = score_recentred(model, cs, rows)
    assert np.allclose(sr.scores[2], 0.0) and np.allclose(sr.scores[0], 6.0)
    assert np.array_equal(model.standardizer.mean, np.zeros(3))


def test_recentring_restores_the_model_after_an_error(patched, monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(tr, "score_record", lambda m, cs: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        score_recentred(model, make_cs(), np.arange(5))
    assert np.array_equal(model.standardizer.mean, np.zeros(3))


def test_recentring_needs_a_standardizer(patched):
    model = FakeModel()
    model.standardizer = None
    with pytest.raises(EvaluationError):
        score_recentred(model, make_cs(), np.arange(5))


def test_calibrated_pair_removes_the_same_cycles_from_both_variants(patched):
    out = calibrated_pair(FakeModel(), make_cs(), 5)
    (cal_p, ev_p), (cal_r, ev_r) = out["plain"], out["recentred"]
    assert np.array_equal(cal_p.index, cal_r.index) and np.array_equal(ev_p.index, ev_r.index) and len(ev_p.scores) == 25
    assert not np.allclose(ev_p.scores, ev_r.scores)


def test_calibrated_pair_none_when_too_few_calibration_cycles(patched):
    assert calibrated_pair(FakeModel(), make_cs(n=30, path_from=3), 5) is None


def test_calibration_threshold_is_mean_plus_c_sd():
    config = load_config()
    cal = ScoredRecord("r", np.arange(5), np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.zeros(5, int), np.ones(5, bool), np.arange(5.0), np.ones(5), np.arange(5.0))
    expected = 3.0 + config.thresholds.std_factor * np.std([1, 2, 3, 4, 5])
    assert calibration_threshold(cal, config.thresholds) == pytest.approx(expected)


def test_calibrated_pair_centres_on_the_first_n_center_cycles(patched):
    cs = make_cs()
    all5 = calibrated_pair(FakeModel(), cs, 5)["recentred"][1].scores
    first3 = calibrated_pair(FakeModel(), cs, 5, n_center=3)["recentred"][1].scores
    assert not np.allclose(all5, first3)  # mean of cycles 0..4 is 2, of 0..2 is 1: another centre, other scores
    only = calibrated_pair(FakeModel(), cs, 5, n_center=3)
    assert len(only["plain"][0].scores) == 5 and len(only["plain"][1].scores) == 25  # the threshold still has all 5 cycles, all 5 are left out


def test_calibrated_pair_refuses_a_centre_larger_than_the_calibration(patched):
    with pytest.raises(EvaluationError):
        calibrated_pair(FakeModel(), make_cs(), 5, n_center=6)
