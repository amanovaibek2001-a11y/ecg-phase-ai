"""Cardiac cycles and RR from R peaks (TD-30)."""

import numpy as np
import pytest

from ecg_phase_ai.config import load_config
from ecg_phase_ai.cycle_analysis import Cycle, CycleBuilder, RPeak, RPeakDetector, midpoint
from ecg_phase_ai.generator import generate_anomalous_ecg, generate_normal_ecg
from ecg_phase_ai.preprocessing import CausalFilter, PreprocessingError

FS = 360.0


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return load_config(tmp_path_factory.mktemp("empty"))


def simulation(rec):
    """generate_normal_ecg returns the simulation itself, generate_anomalous_ecg an annotated record that holds it."""
    return getattr(rec, "simulation", rec)


def peaks(samples, delay=30):
    return [RPeak(int(s), int(s) + delay, 1.0) for s in samples]


def test_cycles_of_a_known_series():
    cycles = CycleBuilder().process(peaks([100, 460, 800, 1180]))
    assert [c.r_sample for c in cycles] == [460, 800]  # first and last beat have one neighbour only
    first, second = cycles
    assert (first.index, first.rr_prev, first.rr_next) == (1, 360, 340)
    assert (first.start, first.end) == (midpoint(100, 460), midpoint(460, 800)) == (280, 630)
    assert first.end == second.start  # the cycles tile the signal without gaps or overlaps
    assert (second.index, second.rr_prev, second.rr_next) == (2, 340, 380)


def test_cycle_contains_its_r_peak_and_is_known_only_after_the_next_beat():
    beats = peaks([100, 460, 800, 1180, 1500, 1900])
    for c, nxt in zip(CycleBuilder().process(beats), beats[2:]):
        assert c.start <= c.r_sample < c.end
        assert c.complete_at == nxt.detected_at  # cannot be known earlier
        assert c.end < nxt.sample <= nxt.detected_at  # all its samples have been seen when it is announced
        assert c.detected_at < c.complete_at


def test_feeding_beats_in_any_pieces_gives_the_same_cycles():
    beats = peaks(np.cumsum([100, 360, 340, 380, 410, 300, 350, 360]))
    whole = CycleBuilder().process(beats)
    for step in (1, 2, 3):
        builder, out = CycleBuilder(), []
        for i in range(0, len(beats), step):
            out += builder.process(beats[i : i + step])
        assert out == whole
    assert CycleBuilder().process(beats[:2]) == []  # two beats: no cycle with both neighbours


def test_beats_out_of_order_are_an_error():
    builder = CycleBuilder()
    builder.process(peaks([500]))
    for wrong in (400, 500):
        with pytest.raises(PreprocessingError, match="increasing"):
            builder.process(peaks([wrong]))


def test_reset_forgets_the_stream():
    builder = CycleBuilder()
    builder.process(peaks([100, 460, 800]))
    builder.reset()
    assert builder.beats_seen == 0
    assert builder.process(peaks([100, 460])) == []


def test_midpoint_is_symmetric_in_tiling():
    for a, b in ((0, 1), (3, 8), (100, 461)):
        assert a < midpoint(a, b) <= b


@pytest.mark.parametrize("kind", ["normal", "premature_beat", "rr_change"])
def test_cycles_from_true_peaks_match_the_cycles_of_the_generator(cfg, kind):
    if kind == "normal":
        rec = generate_normal_ecg(cfg, 120.0, seed=3)
    else:
        rec = generate_anomalous_ecg(cfg, 150.0, severity="severe", n_events=3, types=[kind], seed=1)
    sim = simulation(rec)
    r = np.asarray(sim.r_samples)
    bounds = np.asarray(sim.beat_bounds_s) * FS  # beat k = [bounds[k], bounds[k+1])
    cycles = CycleBuilder().process(peaks(r))
    assert len(cycles) == len(r) - 2
    for c in cycles:
        assert abs(c.start - bounds[c.index]) <= 2 and abs(c.end - bounds[c.index + 1]) <= 2
        assert c.rr_prev == r[c.index] - r[c.index - 1] and c.rr_next == r[c.index + 1] - r[c.index]


def test_cycles_from_detected_peaks_stay_close_to_the_truth(cfg):
    rec = generate_normal_ecg(cfg, 120.0, seed=5)
    raw = CausalFilter(cfg.preprocessing, FS).process(np.asarray(rec.signal, dtype=float)).raw
    beats = RPeakDetector(cfg.rpeak, FS).process(raw)
    bounds = np.asarray(simulation(rec).beat_bounds_s) * FS
    truth_r = np.asarray(simulation(rec).r_samples)
    cycles = CycleBuilder().process(beats)
    assert len(cycles) >= len(truth_r) - 4
    tolerance = int(round(0.05 * FS))
    for c in cycles:
        k = int(np.argmin(np.abs(truth_r - c.r_sample)))
        assert abs(truth_r[k] - c.r_sample) <= tolerance
        assert abs(c.start - bounds[k]) <= tolerance and abs(c.end - bounds[k + 1]) <= tolerance


def test_cycle_is_a_plain_value():
    c = Cycle(1, 460, 280, 630, 360, 340, 490, 830)
    assert c == Cycle(1, 460, 280, 630, 360, 340, 490, 830)
    with pytest.raises(Exception):
        c.start = 0  # frozen
