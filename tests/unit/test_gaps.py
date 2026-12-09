"""Dropout of R-peak detection (step 3.6, TD-32)."""

from dataclasses import replace

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, RPeakConfig, load_config
from ecg_phase_ai.cycle_analysis import GapMonitor, RPeak, RPeakGap
from ecg_phase_ai.generator import generate_normal_ecg
from ecg_phase_ai.pipeline import Pipeline, compute_reference
from ecg_phase_ai.preprocessing import PreprocessingError

FS = 360.0


def beat(sample, delay=40):
    return RPeak(sample=sample, detected_at=sample + delay, mwi_value=1.0)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_gap_monitor_reports_closed_gaps_only_beyond_the_limit():
    monitor = GapMonitor(RPeakConfig(gap_max_s=3.0), FS)
    limit = 1080
    assert monitor.process([beat(300), beat(300 + limit)], 2000) == []  # exactly the limit is not a gap
    gaps = monitor.process([beat(300 + limit + limit + 1)], 4000)
    assert gaps == [RPeakGap(300 + limit, 300 + 2 * limit + 1, 300 + 2 * limit + 1 + 40)]
    assert gaps[0].duration_s(FS) == pytest.approx((limit + 1) / FS)


def test_open_gap_and_the_start_of_the_stream():
    monitor = GapMonitor(RPeakConfig(gap_max_s=3.0), FS)
    assert monitor.process([], 1000) == [] and not monitor.open
    assert monitor.process([], 1081) == [] and monitor.open  # nothing ever came: open from 3 s after the start
    assert monitor.process([beat(1100)], 1200) == [RPeakGap(0, 1100, 1140)] and not monitor.open  # a late first beat is a closed gap
    monitor.process([], 1100 + 1080)
    assert not monitor.open
    monitor.process([], 1100 + 1081)
    assert monitor.open
    monitor.reset()
    assert not monitor.open and monitor.process([beat(10)], 20) == []


def test_gap_monitor_refuses_beats_out_of_order():
    monitor = GapMonitor(RPeakConfig(), FS)
    monitor.process([beat(500)], 600)
    with pytest.raises(PreprocessingError):
        monitor.process([beat(400)], 700)
    with pytest.raises(PreprocessingError):
        GapMonitor(RPeakConfig(), 0.0)


@pytest.mark.parametrize("value", [0.5, 61.0, float("nan")])
def test_bad_gap_limit_is_rejected(value):
    with pytest.raises(ConfigError):
        replace(RPeakConfig(), gap_max_s=value)


@pytest.fixture(scope="module")
def stream(cfg):
    sim = generate_normal_ecg(cfg, 90.0, seed=11)
    x = np.asarray(sim.signal, dtype=float)
    return x, compute_reference(cfg, FS, x[: int(15 * FS)])


def run(cfg, ref, x, size):
    pipe = Pipeline(cfg, scale=ref.scale, qrs_height=ref.qrs_height)
    gaps, open_states, pos = [], [], 0
    while pos < len(x):
        out = pipe.process(x[pos : pos + size])
        gaps += out.gaps
        open_states.append((pos + len(x[pos : pos + size]), out.gap_open))
        pos += size
    return gaps, open_states


def test_a_clean_record_has_no_gaps(cfg, stream):
    x, ref = stream
    gaps, open_states = run(cfg, ref, x, 360)
    assert gaps == [] and not any(state for _, state in open_states)


def test_a_dropout_gives_one_gap_that_is_open_while_it_lasts(cfg, stream):
    x, ref = stream
    cut = x.copy()
    cut[int(30 * FS) : int(42 * FS)] = 0.0  # 12 s of silence
    gaps, open_states = run(cfg, ref, cut, 360)
    assert len(gaps) == 1
    g = gaps[0]
    assert 29 * FS < g.start < 31 * FS and g.end > 42 * FS and g.duration_s(FS) > 11.0
    open_at = [t for t, state in open_states if state]
    assert open_at and min(open_at) >= 32.5 * FS and max(open_at) < g.end + 360
    assert not open_states[-1][1]  # the record goes on after the dropout
    # closed gaps do not depend on how the stream is cut
    for size in (1, 100, 5000):
        assert run(cfg, ref, cut, size)[0] == gaps


def test_reset_forgets_an_open_gap(cfg, stream):
    x, ref = stream
    pipe = Pipeline(cfg, scale=ref.scale, qrs_height=ref.qrs_height)
    assert pipe.process(np.zeros(int(8 * FS))).gap_open
    pipe.reset()
    assert not pipe.process(x[: int(2 * FS)]).gap_open
