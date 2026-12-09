"""Statistics of detected beats in a window (step 3.6, D2)."""

import numpy as np
import pytest

from ecg_phase_ai.cycle_analysis import FEATURES, beat_window_features, peak_amplitudes

FS = 360.0


def test_regular_beats():
    beats = np.arange(360, 3600, 360)  # 1 s apart: 9 beats in [0, 3600)
    f = beat_window_features(beats, np.ones(len(beats)), 0, 3600, FS)
    assert set(f) == set(FEATURES)
    assert f["rate_bpm"] == pytest.approx(54.0)  # 9 beats in 10 s
    assert f["rr_min_s"] == f["rr_max_s"] == pytest.approx(1.0) and f["rr_cv"] == pytest.approx(0.0)
    assert f["longest_gap_s"] == pytest.approx(1.0)
    assert f["amp_ratio"] == pytest.approx(1.0) and f["amp_mad_rel"] == pytest.approx(0.0)


def test_only_beats_inside_the_window_count():
    beats = np.array([100, 500, 900, 1300, 1700, 5000])
    f = beat_window_features(beats, np.ones(6), 400, 1800, FS)
    assert f["rate_bpm"] == pytest.approx(60.0 * 4 / (1400 / FS))
    assert f["rr_min_s"] == pytest.approx(400 / FS)


def test_gap_includes_the_edges_of_the_window():
    f = beat_window_features(np.array([3000]), np.array([1.0]), 0, 3600, FS)
    assert f["longest_gap_s"] == pytest.approx(3000 / FS)
    assert np.isnan(f["rr_min_s"]) and np.isnan(f["rr_cv"])  # one beat: no RR
    empty = beat_window_features(np.array([]), np.array([]), 0, 3600, FS)
    assert empty["rate_bpm"] == 0.0 and empty["longest_gap_s"] == pytest.approx(10.0) and np.isnan(empty["amp_ratio"])


def test_spread_needs_enough_beats():
    few = beat_window_features(np.array([100, 500, 900]), np.array([1.0, 2.0, 1.0]), 0, 3600, FS)
    assert not np.isnan(few["rr_min_s"]) and np.isnan(few["rr_cv"]) and np.isnan(few["amp_ratio"])


def test_amplitude_spread_and_irregular_rhythm():
    beats = np.array([100, 460, 820, 1180, 1540])
    amps = np.array([1.0, 1.0, 4.0, 1.0, 1.0])
    f = beat_window_features(beats, amps, 0, 3600, FS)
    assert f["amp_ratio"] == pytest.approx(4.0) and f["amp_mad_rel"] == pytest.approx(0.0)  # one outlier: the robust spread ignores it
    irregular = beat_window_features(np.array([100, 460, 640, 1180, 1540]), np.ones(5), 0, 3600, FS)
    assert irregular["rr_cv"] > 0.3 and irregular["rr_min_s"] == pytest.approx(0.5)


def test_zero_amplitude_gives_no_ratio():
    f = beat_window_features(np.arange(100, 2000, 300), np.zeros(7), 0, 3600, FS)
    assert np.isnan(f["amp_ratio"]) and np.isnan(f["amp_mad_rel"])


@pytest.mark.parametrize(
    "beats, amps, start, stop, fs",
    [([5, 3], [1, 1], 0, 10, FS), ([1, 2], [1], 0, 10, FS), ([1], [1], 10, 10, FS), ([1], [1], 0, 10, 0.0)],
)
def test_wrong_input_is_refused(beats, amps, start, stop, fs):
    with pytest.raises(ValueError):
        beat_window_features(beats, amps, start, stop, fs)


def test_peak_amplitudes_take_the_extreme_near_the_beat():
    x = np.zeros(1000)
    x[500], x[300] = -2.5, 1.5
    a = peak_amplitudes(x, [300, 498, 2], FS)  # 498 is within 0.05 s (18 samples) of the dip at 500
    assert list(a) == [1.5, 2.5, 0.0]
    assert np.isnan(peak_amplitudes(x, [5000], FS)[0])
