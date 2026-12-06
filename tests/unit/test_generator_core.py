"""Step 2.1: ECGSYN-style core and normal rhythm."""

import math

import numpy as np
import pytest

from ecg_phase_ai.config import GeneratorConfig, load_config
from ecg_phase_ai.generator import (
    BASE_A,
    BASE_B,
    GeneratorError,
    Morphology,
    constant_rr_plan,
    generate_normal_ecg,
    hr_modulation,
    simulate_ecg,
)
from ecg_phase_ai.generator.ecgsyn import _integrate_z, _phase_knots


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    # regular rhythm (hr_std_bpm = 0): these tests check the model core, variability is tested separately
    return load_config(tmp_path_factory.mktemp("empty"), overrides={"generator": {"hr_std_bpm": 0.0}})


# ---------- model constants (Table 1 of McSharry et al., 2003) ----------

def test_morphology_matches_paper_table_at_60_bpm():
    m = Morphology.default(60.0)
    assert m.a == BASE_A == (1.2, -5.0, 30.0, -7.5, 0.75)
    assert m.b == BASE_B == (0.25, 0.1, 0.1, 0.1, 0.4)
    expected = (-math.pi / 3, -math.pi / 12, 0.0, math.pi / 12, math.pi / 2)
    assert m.theta == pytest.approx(expected)


def test_heart_rate_modulation_of_morphology():
    # 240 bpm -> alpha = 2: widths and Q/S angles double, P angle scales by sqrt(alpha), T is fixed
    m = Morphology.default(240.0)
    assert hr_modulation(240.0) == pytest.approx(2.0)
    assert m.b == pytest.approx(tuple(2.0 * v for v in BASE_B))
    assert m.theta[0] == pytest.approx(-math.pi / 3 * math.sqrt(2.0))
    assert m.theta[1] == pytest.approx(-math.pi / 6)
    assert m.theta[3] == pytest.approx(math.pi / 6)
    assert m.theta[4] == pytest.approx(math.pi / 2)


# ---------- basic properties ----------

def test_deterministic(cfg):
    a = generate_normal_ecg(cfg, 8.0)
    b = generate_normal_ecg(cfg, 8.0)
    assert np.array_equal(a.signal, b.signal)
    assert np.array_equal(a.r_samples, b.r_samples)


@pytest.mark.parametrize("duration", [5.0, 7.3])
def test_exact_length(cfg, duration):
    sim = generate_normal_ecg(cfg, duration)
    assert len(sim.signal) == int(round(duration * cfg.signal.sampling_rate_hz))
    assert np.all(np.isfinite(sim.signal))


def test_other_sampling_rate():
    cfg250 = load_config(overrides={"signal": {"sampling_rate_hz": 250.0}, "generator": {"hr_std_bpm": 0.0}})
    sim = generate_normal_ecg(cfg250, 6.0)
    assert sim.fs == 250.0
    assert len(sim.signal) == 1500
    assert np.diff(sim.r_samples)[0] == 250  # 60 bpm


@pytest.mark.parametrize("hr", [40.0, 60.0, 75.0, 120.0])
def test_r_spacing_follows_heart_rate(cfg, hr):
    sim = generate_normal_ecg(cfg, 20.0, heart_rate_bpm=hr)
    expected = cfg.signal.sampling_rate_hz * 60.0 / hr
    assert np.diff(sim.r_samples) == pytest.approx(expected, abs=1.0)


def test_ground_truth_r_samples_are_signal_maxima(cfg):
    sim = generate_normal_ecg(cfg, 20.0)
    for k in sim.r_samples[1:-1]:
        window = sim.signal[k - 3 : k + 4]
        assert abs(int(np.argmax(window)) - 3) <= 1


def test_nominal_amplitude_and_baseline(cfg):
    sim = generate_normal_ecg(cfg, 20.0)
    mid = sim.r_samples[len(sim.r_samples) // 2]
    assert sim.signal[mid] == pytest.approx(cfg.generator.r_amplitude, rel=0.01)
    for b in sim.beat_bounds_s[2:-2]:
        assert abs(sim.signal[int(round(b * sim.fs))]) < 0.02  # diastolic baseline is 0


def test_wave_signs_and_timing_follow_angles(cfg):
    """P, R, T are positive extrema and Q, S negative ones, near the angles of the model."""
    hr = 60.0
    sim = generate_normal_ecg(cfg, 20.0, heart_rate_bpm=hr)
    m = Morphology.default(hr)
    k = 6
    r_time = sim.r_times_s[k]
    for theta, kind in zip(m.theta, ("max", "min", "max", "min", "max")):
        center = int(round((r_time + theta / (2 * math.pi) * 60.0 / hr) * sim.fs))
        half = int(0.05 * sim.fs)
        window = sim.signal[center - half : center + half + 1]
        index = int(np.argmax(window) if kind == "max" else np.argmin(window))
        assert abs(index - half) <= int(0.015 * sim.fs)  # within 15 ms of the angle
        assert (window[index] > 0.05) if kind == "max" else (window[index] < -0.05)


def test_rr_plan_is_followed_exactly():
    rr = np.array([1.0, 0.8, 1.2, 0.6, 1.0, 1.0])
    sim = simulate_ecg(rr, Morphology.default(60.0), warmup_s=4.0)
    assert np.diff(sim.r_times_s) == pytest.approx(rr[:-1])  # analytical ground truth
    assert np.diff(sim.r_samples) == pytest.approx(rr[:-1] * sim.fs, abs=1.0)
    assert sim.beat_bounds_s[0] == 0.0
    assert np.all(np.diff(sim.beat_bounds_s) > 0)
    assert sim.duration_s == pytest.approx(sim.beat_bounds_s[-1], abs=1.0 / sim.fs)


def test_amplitude_scales_control_waves(cfg):
    base = generate_normal_ecg(cfg, 12.0)
    k = base.r_samples[4]
    p_idx = k - int(round(60.0 / 60.0 / 6 * base.fs))  # P is about 1/6 of a cycle before R
    no_p = simulate_ecg(
        constant_rr_plan(60.0, 12.0), Morphology.default(60.0, p_scale=0.0), fs=base.fs,
        reference_morphology=Morphology.default(60.0),
    )
    assert base.signal[p_idx - 5 : p_idx + 6].max() > 0.15
    assert no_p.signal[p_idx - 5 : p_idx + 6].max() < 0.05

    small_qrs = simulate_ecg(
        constant_rr_plan(60.0, 12.0), Morphology.default(60.0, qrs_scale=0.5), fs=base.fs,
        reference_morphology=Morphology.default(60.0),
    )
    assert small_qrs.signal[small_qrs.r_samples[4]] == pytest.approx(0.5, abs=0.06)


def test_result_is_close_to_finer_integration():
    rr = constant_rr_plan(75.0, 15.0)
    m = Morphology.default(75.0)
    coarse = simulate_ecg(rr, m, internal_factor=2)
    fine = simulate_ecg(rr, m, internal_factor=8)
    assert np.max(np.abs(coarse.signal - fine.signal)) < 0.01


def test_matches_runge_kutta_of_the_full_three_ode_system():
    """Plain RK4 on (x, y, z), as in the original ECGSYN, versus the reduced form used here."""
    rr_all = np.array([1.0, 0.9, 1.1, 0.8, 1.0, 1.2, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0])
    fint = 1440.0
    r_times, knot_t, knot_phi = _phase_knots(rr_all)
    n = int(6.0 * fint)
    t = np.arange(n) / fint
    morph = Morphology.default(60.0)
    z_fast = _integrate_z(t, knot_t, knot_phi, [morph] * len(rr_all))

    a, b, th = (np.array(v) for v in (morph.a, morph.b, morph.theta))

    def wrap(v):
        return (v + math.pi) % (2 * math.pi) - math.pi

    def deriv(s, omega):
        x, y, z = s
        alpha = 1.0 - math.hypot(x, y)
        d = wrap(math.atan2(y, x) - th)
        return np.array([alpha * x - omega * y, alpha * y + omega * x, -np.sum(a * d * np.exp(-(d**2) / (2 * b**2))) - z])

    dt = 1.0 / fint
    state = np.array([-1.0, 0.0, 0.0])
    omega = 2 * math.pi / rr_all[0]
    z_ref = np.empty(n)
    previous = math.atan2(state[1], state[0])
    crossings = 0
    for i in range(n):
        z_ref[i] = state[2]
        k1 = deriv(state, omega)
        k2 = deriv(state + dt / 2 * k1, omega)
        k3 = deriv(state + dt / 2 * k2, omega)
        k4 = deriv(state + dt * k3, omega)
        state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        current = math.atan2(state[1], state[0])
        if previous < 0 <= current < math.pi / 2:  # R crossing: switch omega to the next RR
            omega = 2 * math.pi / rr_all[crossings]
            crossings += 1
        previous = current

    span = z_ref.max() - z_ref.min()
    assert np.max(np.abs(z_fast - z_ref)) < 0.01 * span  # measured about 0.2 % of the range


# ---------- crop and validation ----------

def test_crop_cuts_ground_truth(cfg):
    sim = generate_normal_ecg(cfg, 10.0).crop(1000)
    assert len(sim.signal) == 1000
    assert sim.r_samples.max() < 1000
    assert sim.beat_bounds_s.max() <= 1000 / sim.fs


@pytest.mark.parametrize("rr", [[], [0.05, 1.0], [1.0, 9.0], [1.0, float("nan")], [[1.0, 1.0]]])
def test_bad_rr_rejected(rr):
    with pytest.raises(GeneratorError):
        simulate_ecg(rr, Morphology.default(60.0))


def test_other_bad_inputs_rejected():
    rr = [1.0, 1.0]
    m = Morphology.default(60.0)
    with pytest.raises(GeneratorError):
        simulate_ecg(rr, m, fs=0.0)
    with pytest.raises(GeneratorError):
        simulate_ecg(rr, m, internal_factor=0)
    with pytest.raises(GeneratorError):
        simulate_ecg(rr, [m])  # one Morphology per beat is required
    with pytest.raises(GeneratorError):
        Morphology.default(60.0, width_scale=0.0)
    with pytest.raises(GeneratorError):
        Morphology.default(-5.0)
    with pytest.raises(GeneratorError):
        constant_rr_plan(60.0, 0.0)


def test_per_beat_morphology_is_applied():
    rr = np.full(8, 1.0)
    normal = Morphology.default(60.0)
    wide = Morphology.default(60.0, width_scale=2.0)
    morphs = [normal] * 4 + [wide] + [normal] * 3
    sim = simulate_ecg(rr, morphs, warmup_s=4.0, reference_morphology=normal)
    base = simulate_ecg(rr, normal, warmup_s=4.0)
    assert np.array_equal(sim.signal[: int(3.5 * sim.fs)], base.signal[: int(3.5 * sim.fs)])
    assert not np.allclose(sim.signal[4 * 360 : 5 * 360], base.signal[4 * 360 : 5 * 360])


def test_generator_config_validation():
    for bad in ({"heart_rate_bpm": 500.0}, {"qrs_amplitude_scale": 0.0}, {"internal_factor": 0}, {"warmup_s": -1.0}):
        with pytest.raises(Exception, match="'"):
            GeneratorConfig(**bad)
