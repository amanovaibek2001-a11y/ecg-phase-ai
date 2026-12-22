"""Label rules of step 6.6 (TD-51): the own-beat rules S1 and S2 against the strict rule S0."""

from types import SimpleNamespace

import numpy as np
import pytest

from ecg_phase_ai.evaluation import RULES, ScoredRecord, prevalence, relabel
from ecg_phase_ai.evaluation.metrics import EvaluationError


def make(symbols, labels, index=None):
    n = len(symbols)
    idx = np.arange(n) + 10 if index is None else np.asarray(index)
    cs = SimpleNamespace(index=idx, symbol=np.array(symbols, dtype="U2"))
    sr = ScoredRecord("r", idx.copy(), np.linspace(0, 1, n), np.array(labels), np.array(labels) == 0, np.arange(n) * 1.0, np.ones(n), np.arange(n) * 1.0)
    return sr, cs


def test_strict_rule_returns_the_record_unchanged():
    sr, cs = make(["N", "L"], [0, 1])
    assert relabel(sr, cs, "S0") is sr


def test_own_beat_rule_s1_only_n_is_normal():
    sr, cs = make(["N", "L", "V", "R", "N"], [1, 1, 1, 1, 1])  # all strict pathology (e.g. a neighbour V in every window)
    assert list(relabel(sr, cs, "S1").label) == [0, 1, 1, 1, 0]


def test_own_beat_rule_s2_blocks_are_normal():
    sr, cs = make(["N", "L", "V", "R", "A"], [1, 1, 1, 1, 1])
    assert list(relabel(sr, cs, "S2").label) == [0, 0, 1, 0, 1]


def test_a_cycle_without_an_own_beat_keeps_its_strict_label():
    sr, cs = make(["", "", "N"], [1, 0, 1])
    assert list(relabel(sr, cs, "S2").label) == [1, 0, 0]


def test_only_the_labels_change():
    sr, cs = make(["N", "V"], [1, 0])
    new = relabel(sr, cs, "S1")
    assert np.array_equal(new.scores, sr.scores) and np.array_equal(new.clean, sr.clean) and np.array_equal(new.index, sr.index)


def test_cycle_numbers_are_matched_not_positions():
    # the cycle set has more cycles than were scored and its cycle numbers are not 0..n
    cs = SimpleNamespace(index=np.array([5, 7, 9, 11]), symbol=np.array(["N", "V", "L", "N"], dtype="U2"))
    sr = ScoredRecord("r", np.array([7, 9]), np.array([0.5, 0.6]), np.array([1, 1]), np.array([False, False]), np.zeros(2), np.ones(2), np.zeros(2))
    assert list(relabel(sr, cs, "S2").label) == [1, 0]


def test_a_scored_cycle_missing_from_the_cycle_set_is_an_error():
    cs = SimpleNamespace(index=np.array([1, 2]), symbol=np.array(["N", "N"], dtype="U2"))
    sr = ScoredRecord("r", np.array([3]), np.array([0.5]), np.array([0]), np.array([True]), np.zeros(1), np.ones(1), np.zeros(1))
    with pytest.raises(EvaluationError):
        relabel(sr, cs, "S1")


def test_unknown_rule_is_an_error():
    sr, cs = make(["N"], [0])
    with pytest.raises(EvaluationError):
        relabel(sr, cs, "S9")


def test_prevalence_lists_records_with_more_than_half_pathology():
    a, _ = make(["L"] * 4, [1, 1, 1, 0])
    b, _ = make(["N"] * 4, [0, 0, 0, 1])
    b.record = "q"
    p = prevalence([a, b])
    assert p["n"] == 8 and p["n_pathology"] == 4 and p["share"] == 0.5 and p["records_over_half"] == ["r"]


def test_rules_are_the_three_documented():
    assert RULES == ("S0", "S1", "S2")
