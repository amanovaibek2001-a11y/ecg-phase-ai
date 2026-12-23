"""Step 7.3 (TD-59): the detection state machine gives the same alarms as the offline rule, and its states and log are as documented."""

from dataclasses import dataclass

import numpy as np
import pytest

from ecg_phase_ai.config import ThresholdConfig
from ecg_phase_ai.detection import DetectionState, Detector, DetectorParams, ThresholdError, run_detector
from ecg_phase_ai.evaluation.events import raise_alarms

S = DetectionState


@dataclass
class Cyc:
    index: int
    r_sample: int
    score: float
    known_at: int
    scorable: bool = True


def cycles(scores, step=300, lag=60):
    return [Cyc(i, 1000 + i * step, float(s), 1000 + i * step + lag) for i, s in enumerate(scores)]


def states(d, scores):
    return [x.state for x in d.feed(cycles(scores))]


# ---- the alarm rule is the offline one ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(12))
def test_alarms_equal_the_offline_rule(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(40, 400))
    m = int(rng.integers(1, 6))
    k = int(rng.integers(1, m + 1))
    hyst = int(rng.integers(1, 6))
    scores = np.where(rng.random(n) < rng.uniform(0.02, 0.5), 2.0, 0.5)
    cs = cycles(scores)
    d = run_detector(DetectorParams(1.0, k, m, hyst), cs)
    known = np.array([c.known_at for c in cs], dtype=float)
    r = np.array([c.r_sample for c in cs], dtype=float)
    off = raise_alarms(scores >= 1.0, known, r, k, m, hyst)
    assert [a.raised_at_sample for a in d.alarms] == [int(a.time_s) for a in off]
    assert [a.onset_r_sample for a in d.alarms] == [int(a.onset_s) for a in off]


# ---- states -------------------------------------------------------------------------------------------------------------------------------------------
def test_normal_warning_anomaly_and_back():
    d = Detector(DetectorParams(1.0, 2, 3, 3))
    got = states(d, [0.1, 0.1, 2.0, 0.1, 0.1, 0.1, 2.0, 2.0, 0.1, 0.1, 0.1, 0.1])
    assert got == [S.NORMAL, S.NORMAL, S.WARNING, S.WARNING, S.WARNING, S.NORMAL,   # one suspicious cycle: WARNING for m cycles, never confirmed
                   S.WARNING, S.ANOMALY,                                             # the second one within m: confirmed
                   S.ANOMALY, S.ANOMALY, S.NORMAL, S.NORMAL]                         # 3 normal cycles in a row re-arm it
    assert len(d.alarms) == 1 and d.alarms[0].cycle_index == 7


def test_the_log_records_every_change_once():
    d = Detector(DetectorParams(1.0, 2, 3, 3))
    d.feed(cycles([0.1, 2.0, 2.0, 0.1, 0.1, 0.1, 0.1]))
    pairs = [(e.from_state, e.to_state) for e in d.log]
    assert pairs == [(S.CALIBRATION, S.NORMAL), (S.NORMAL, S.WARNING), (S.WARNING, S.ANOMALY), (S.ANOMALY, S.NORMAL)]
    assert [e.seq for e in d.log] == [0, 1, 2, 3]
    assert "alarm confirmed" in d.log[2].reason and "alarm cleared" in d.log[3].reason


def test_a_new_alarm_needs_the_hysteresis():
    d = Detector(DetectorParams(1.0, 2, 3, 3))
    d.feed(cycles([2.0, 2.0, 2.0, 2.0, 0.1, 0.1, 2.0, 2.0]))  # the alarm at cycle 1; only 2 quiet cycles: not re-armed, the last two are not an alarm
    assert len(d.alarms) == 1


def test_not_scorable_cycles_are_skipped_and_counted():
    d = Detector(DetectorParams(1.0, 2, 3, 3))
    cs = cycles([0.1, 2.0, 0.1])
    cs[1].scorable = False
    out = d.feed(cs)
    assert len(out) == 2 and d.n_skipped == 1 and d.n_judged == 2 and d.state is S.NORMAL


def test_a_bad_score_is_a_model_error_and_ends_with_the_next_finite_score():
    d = Detector(DetectorParams(1.0, 2, 3, 3))
    got = states(d, [0.1, float("nan"), float("inf"), 0.1, 2.0])
    assert got[1] is S.MODEL_ERROR and got[2] is S.MODEL_ERROR and got[3] is S.NORMAL and got[4] is S.WARNING
    assert d.n_judged == 3  # the two bad cycles were not judged
    assert [(e.from_state, e.to_state) for e in d.log if S.MODEL_ERROR in (e.from_state, e.to_state)] == [(S.NORMAL, S.MODEL_ERROR), (S.MODEL_ERROR, S.NORMAL)]


# ---- the calibrated threshold --------------------------------------------------------------------------------------------------------------------------
def calibrated(n=10, ref_median=0.5, ref_threshold=2.0, **kw):
    return DetectorParams(ref_threshold, 2, 3, 3, n, ref_median, ThresholdConfig(adaptive_cycles=n, **kw))


def test_calibration_does_not_judge_and_sets_the_threshold():
    d = Detector(calibrated(10))
    out = d.feed(cycles([1.0] * 10 + [0.5, 9.0, 9.0]))
    assert [x.state for x in out[:9]] == [S.CALIBRATION] * 9
    assert out[9].state is S.NORMAL and out[9].suspicious is None  # the cycle that completes the calibration is not judged either
    assert d.ratio == pytest.approx(2.0) and d.threshold == pytest.approx(4.0)  # median 1.0 / reference median 0.5, times 2.0
    assert d.calibration_done_at == out[9].known_at
    assert d.n_judged == 3 and len(d.alarms) == 1  # 9.0, 9.0 >= 4.0


def test_the_ratio_is_kept_within_the_limits():
    d = Detector(calibrated(10, adaptive_max_ratio=1.5))
    d.feed(cycles([5.0] * 10))
    assert d.ratio == pytest.approx(1.5) and d.threshold == pytest.approx(3.0)


def test_pathology_in_the_calibration_window_is_ridden_out_by_the_median():
    d = Detector(calibrated(10))
    d.feed(cycles([0.5, 0.5, 9.0, 0.5, 0.5, 9.0, 0.5, 0.5, 0.5, 0.5]))
    assert d.ratio == pytest.approx(1.0)


def test_the_first_cycles_of_a_stream_without_calibration_are_judged_at_once():
    d = Detector(DetectorParams(1.0, 2, 3, 3))
    assert d.feed(cycles([2.0]))[0].suspicious is True


def test_reset_forgets_everything():
    d = Detector(calibrated(10))
    d.feed(cycles([1.0] * 12))
    d.reset()
    assert d.state is S.CALIBRATION and d.log == [] and d.alarms == [] and np.isnan(d.threshold)


def test_wrong_parameters_are_refused():
    for bad in (dict(threshold=0.0), dict(threshold=float("nan")), dict(threshold=1.0, confirm_k=4, confirm_m=3), dict(threshold=1.0, hysteresis_cycles=0),
                dict(threshold=1.0, calibration_cycles=3), dict(threshold=1.0, calibration_cycles=10)):
        with pytest.raises(ThresholdError):
            DetectorParams(**bad)
