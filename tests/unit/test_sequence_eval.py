"""Step 6.9 (TD-55): the helpers of the evaluation of K cycles."""

import numpy as np

from ecg_phase_ai.evaluation import ScoredRecord, k_useful, keep_of, restrict, score_windows, training_row


def rec(name, index, scores):
    n = len(index)
    return ScoredRecord(name, np.asarray(index), np.asarray(scores, float), np.zeros(n, int), np.ones(n, bool), np.arange(n, dtype=float), np.ones(n), np.arange(n, dtype=float))


class FakeModel:
    input_variant, phase_variant = "a", "v1"

    def __init__(self, scores):
        self._scores = scores

    def score(self, cs, rows):
        return np.asarray(self._scores, float)[np.asarray(rows)]


def test_restrict_keeps_only_the_listed_cycles_and_drops_empty_records():
    a = [rec("r1", [0, 1, 2, 3], [1, 2, 3, 4]), rec("r2", [5, 6], [9, 9])]
    got = restrict(a, {"r1": np.array([1, 3, 7]), "r3": np.array([0])})
    assert [r.record for r in got] == ["r1"]
    assert got[0].index.tolist() == [1, 3] and got[0].scores.tolist() == [2, 4] and got[0].r_s.tolist() == [1, 3]
    assert keep_of(a)["r1"].tolist() == [0, 1, 2, 3]


def test_training_row_reads_the_saved_metadata_and_tolerates_old_files():
    meta = {"params": {"epochs_run": 35, "best_epoch": 20, "stopped_early": True, "train_seconds": 31.2, "n_windows": 100, "n_parameters": 5}}
    assert training_row(meta) == {"epochs_run": 35, "best_epoch": 20, "stopped_early": True, "train_seconds": 31.2, "n_windows": 100, "n_parameters": 5}
    assert training_row({})["stopped_early"] is None


def test_k_is_useful_only_with_both_gains_and_no_more_false_cycles():
    g, n = "gain shown", "not shown"
    assert k_useful(g, g, 0.02, 0.03)["useful"] is True
    assert k_useful(g, g, 0.03, 0.03)["useful"] is True
    assert k_useful(g, g, 0.04, 0.03) == {"roc_auc_gain_shown": True, "pr_auc_gain_shown": True, "fpr_not_higher": False, "useful": False}
    assert k_useful(g, n, 0.01, 0.03)["useful"] is False and k_useful("loss shown", g, 0.01, 0.03)["useful"] is False
    assert k_useful(g, g, float("nan"), 0.03)["fpr_not_higher"] is False


def test_score_windows_drops_the_cycles_without_a_window(monkeypatch):
    from ecg_phase_ai.evaluation import sequence

    r = rec("r1", [0, 1, 2, 3], [np.nan, np.nan, 3.0, 4.0])
    monkeypatch.setattr(sequence, "score_record", lambda model, cs: r)
    out = score_windows(object(), object())
    assert out.index.tolist() == [2, 3] and out.scores.tolist() == [3.0, 4.0] and len(out.clean) == 2
    monkeypatch.setattr(sequence, "score_record", lambda model, cs: rec("r1", [0], [np.nan]))
    assert score_windows(object(), object()) is None
    monkeypatch.setattr(sequence, "score_record", lambda model, cs: None)
    assert score_windows(object(), object()) is None


def test_variant_scores_and_window_labels():
    from ecg_phase_ai.evaluation import variant_scores, window_labels
    from ecg_phase_ai.features import LABEL_NORMAL, LABEL_PATHOLOGY

    err = np.array([[1.0, 2.0, 6.0], [4.0, 0.0, 2.0]])
    v = variant_scores(err)
    assert v["mean"].tolist() == [3.0, 2.0] and v["last"].tolist() == [6.0, 2.0] and v["max"].tolist() == [6.0, 4.0]
    n, p = LABEL_NORMAL, LABEL_PATHOLOGY
    wl = np.array([[n, p, n], [n, n, p], [n, n, n], [p, 99, n]])
    lab = window_labels(wl)
    assert lab["y_last"].tolist() == [False, True, False, False]
    assert lab["y_any"].tolist() == [True, True, False, True]
    assert lab["ok_any"].tolist() == [True, True, True, False]  # the code 99 (an artifact) cannot be judged by the label "any of K"
    assert lab["previous_pathology"].tolist() == [True, False, False, True]
    assert window_labels(np.array([[n], [p]]))["previous_pathology"].tolist() == [False, False]
