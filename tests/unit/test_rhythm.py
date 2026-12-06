"""Step 2.2: RR variability."""

import numpy as np
import pytest

from ecg_phase_ai.config import load_config
from ecg_phase_ai.generator import (
    GeneratorError,
    generate_normal_ecg,
    rr_plan,
    rr_series,
    rr_spectrum,
    rr_summary,
)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return load_config(tmp_path_factory.mktemp("empty"))  # defaults: hr_std_bpm = 1


def test_series_has_requested_mean_and_std():
    rng = np.random.default_rng(1)
    x = rr_series(rng, 4096, 8.0, mean_rr_s=0.8, std_rr_s=0.05)
    assert x.mean() == pytest.approx(0.8, abs=1e-12)
    assert x.std() == pytest.approx(0.05, rel=1e-9)


def test_series_amplitude_spectrum_follows_the_model():
    n, fs = 8192, 8.0
    x = rr_series(np.random.default_rng(7), n, fs, 1.0, 0.02)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    band = (f > 0.0) & (f <= 0.6)  # above this S(f) is below floating-point noise
    measured = np.abs(np.fft.rfft(x - x.mean()))[band]
    expected = np.sqrt(rr_spectrum(f))[band]
    ratio = measured / expected
    assert ratio.std() / ratio.mean() < 1e-6  # amplitudes are exactly sqrt(S); only the phases are random


def test_power_is_in_the_physiological_band():
    n, fs = 8192, 8.0
    x = rr_series(np.random.default_rng(3), n, fs, 1.0, 0.02)
    power = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(n, 1.0 / fs)
    in_band = power[(f >= 0.01) & (f <= 0.5)].sum() / power.sum()
    assert in_band > 0.95


def test_zero_std_gives_regular_rhythm():
    plan = rr_plan(seed=1, duration_s=30.0, mean_hr_bpm=75.0, hr_std_bpm=0.0)
    assert np.allclose(plan, 0.8)


def test_plan_statistics_match_the_request():
    plan = rr_plan(seed=5, duration_s=900.0, mean_hr_bpm=60.0, hr_std_bpm=2.0)
    summary = rr_summary(plan)
    assert summary["mean_hr_bpm"] == pytest.approx(60.0, rel=0.03)
    assert summary["sdnn_ms"] == pytest.approx(60.0 * 2.0 / 60.0**2 * 1000.0, rel=0.3)  # 33 ms requested
    assert plan.min() > 0.2


def test_plan_is_deterministic_in_seed():
    a = rr_plan(11, 60.0, 70.0, 2.0)
    b = rr_plan(11, 60.0, 70.0, 2.0)
    c = rr_plan(12, 60.0, 70.0, 2.0)
    assert np.array_equal(a, b)
    assert not np.array_equal(a[: len(c)], c[: len(a)])


def test_plan_covers_duration():
    plan = rr_plan(2, 25.0, 90.0, 3.0)
    assert plan.sum() >= 25.0


def test_too_large_variability_is_rejected():
    with pytest.raises(GeneratorError, match="too large"):
        rr_plan(1, 120.0, 40.0, 30.0)


@pytest.mark.parametrize("kwargs", [dict(duration_s=0.0), dict(mean_hr_bpm=-1.0), dict(hr_std_bpm=-1.0)])
def test_plan_rejects_bad_arguments(kwargs):
    arguments = dict(seed=1, duration_s=10.0, mean_hr_bpm=60.0, hr_std_bpm=1.0)
    arguments.update(kwargs)
    with pytest.raises(GeneratorError):
        rr_plan(**arguments)


def test_summary_needs_enough_beats():
    with pytest.raises(GeneratorError):
        rr_summary(np.array([1.0, 1.0]))


# ---------- end to end ----------

def test_ecg_with_variability_follows_its_rr_plan(cfg):
    sim = generate_normal_ecg(cfg, 40.0, seed=4)
    intervals = np.diff(sim.r_times_s)
    assert np.allclose(intervals, sim.rr_s[: len(intervals)])  # ground truth is the plan
    assert intervals.std() > 0.005  # not perfectly regular
    assert len(sim.signal) == 40 * 360
    for k in sim.r_samples[2:-2]:  # R labels are still local maxima
        assert abs(int(np.argmax(sim.signal[k - 3 : k + 4])) - 3) <= 1


def test_ecg_is_deterministic_in_seed(cfg):
    a = generate_normal_ecg(cfg, 20.0, seed=9)
    b = generate_normal_ecg(cfg, 20.0, seed=9)
    c = generate_normal_ecg(cfg, 20.0, seed=10)
    assert np.array_equal(a.signal, b.signal)
    assert not np.array_equal(a.signal, c.signal)


def test_default_seed_comes_from_the_configuration(cfg):
    a = generate_normal_ecg(cfg, 20.0)
    b = generate_normal_ecg(cfg, 20.0, seed=cfg.system.seed)
    assert np.array_equal(a.signal, b.signal)


def test_r_amplitude_is_modulated_by_rr(cfg):
    """As in the original model, the height of R follows from the RR interval."""
    sim = generate_normal_ecg(cfg, 120.0, seed=6, hr_std_bpm=4.0)
    heights = sim.signal[sim.r_samples[2:-2]]
    assert heights.std() > 0.001
    assert 0.8 < heights.mean() < 1.2
