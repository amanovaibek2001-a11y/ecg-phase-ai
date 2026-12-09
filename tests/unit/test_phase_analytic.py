"""Step 4.3: amplitude, phase, instantaneous frequency and the mask of the causal phase representation."""

from dataclasses import replace

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, PhaseConfig, load_config
from ecg_phase_ai.generator import generate_normal_ecg
from ecg_phase_ai.phase import CausalHilbert, CausalPhase, PhaseError, analytic_reference, phase_from_iq

FS = 360.0
FIELDS = ("i", "q", "amplitude", "phase", "unwrapped", "frequency_hz", "valid", "frequency_valid")


def sine(f, n=4000, phase=0.0, amp=1.0):
    return amp * np.cos(2 * np.pi * f * np.arange(n) / FS + phase)


def run(x, sizes, reference=1.0, config=None):
    cfg = config or load_config().phase
    p = CausalPhase(cfg, FS, reference)
    pos, k, outs = 0, 0, []
    while pos < len(x):
        size = sizes[k % len(sizes)]
        out = p.process(x[pos : pos + size])
        if len(out.i):
            outs.append(out)
        pos += size
        k += 1
    return outs[0].start, {f: np.concatenate([getattr(o, f) for o in outs]) for f in FIELDS}


def test_cosine_has_unit_amplitude_and_a_linear_phase_and_the_right_frequency():
    x = sine(10.0, phase=0.4)
    start, r = run(x, [100000])
    good = slice(100, None)
    assert np.max(np.abs(r["amplitude"][good] - 1.0)) < 0.01
    m = start + np.arange(len(r["phase"]))
    expected = 2 * np.pi * 10.0 * m / FS + 0.4
    assert np.max(np.abs(r["unwrapped"][good] - expected[good])) < 0.05  # the unwrapped phase follows the true phase
    assert np.max(np.abs(r["frequency_hz"][good] - 10.0)) < 0.2
    assert np.all(r["valid"][good]) and np.all(r["frequency_valid"][good])


def test_wrapped_phase_range_and_continuity_of_the_unwrapped_phase():
    _, r = run(sine(20.0, 3000), [500])
    assert np.all(r["phase"] > -np.pi - 1e-12) and np.all(r["phase"] <= np.pi + 1e-12)
    assert np.max(np.abs(np.diff(r["unwrapped"]))) < np.pi  # no jumps
    assert np.allclose(np.cos(r["unwrapped"]), np.cos(r["phase"]), atol=1e-9)  # the same angle


@pytest.mark.parametrize("sizes", [[1], [7], [50, 51], [360], [1, 100, 3, 999], [100000]])
def test_result_does_not_depend_on_chunking(sizes):
    x = generate_normal_ecg(load_config(), 12.0, heart_rate_bpm=70.0, seed=2).signal
    s0, r0 = run(x, [100000])
    s1, r1 = run(x, sizes)
    assert s0 == s1 == 0
    for name in FIELDS:
        assert np.array_equal(np.isnan(r0[name].astype(float)), np.isnan(r1[name].astype(float))), name
        assert np.allclose(r0[name].astype(float), r1[name].astype(float), atol=1e-9, equal_nan=True), name


def test_streaming_equals_the_whole_signal_oracle():
    cfg = load_config().phase
    x = generate_normal_ecg(load_config(), 10.0, heart_rate_bpm=65.0, seed=3).signal
    h = CausalHilbert(cfg, FS).process(x)
    oracle = phase_from_iq(h.i, h.q, FS, 1.0, cfg.mask_min_amplitude)
    _, r = run(x, [333])
    for name in FIELDS:
        assert np.allclose(getattr(oracle, name).astype(float), r[name].astype(float), atol=1e-9, equal_nan=True), name


def test_mask_marks_low_amplitude_and_frequency_needs_two_valid_samples():
    x = sine(10.0, 3000)
    x[1200:1500] = 0.0  # a silent stretch: the amplitude is small there, the phase is not defined
    start, r = run(x, [250], reference=1.0)
    m = start + np.arange(len(r["valid"]))
    inside = (m > 1200 + 120) & (m < 1500 - 120)  # well inside, away from the edges that the filter smears
    assert not np.any(r["valid"][inside]) and not np.any(r["frequency_valid"][inside])
    assert np.all(r["valid"][(m > 300) & (m < 1000)])
    # the values are still there (nothing is hidden or invented), the flags say they cannot be trusted
    assert np.all(np.isfinite(r["phase"])) and np.all(np.isfinite(r["unwrapped"]))
    both = r["valid"][1:] & r["valid"][:-1]
    assert np.array_equal(r["frequency_valid"][1:], both)
    assert not r["frequency_valid"][0]


def test_threshold_is_the_share_of_the_reference_amplitude():
    x = sine(10.0, 2000, amp=0.5)
    _, a = run(x, [400], reference=1.0)  # 0.5 >= 0.1 * 1.0
    _, b = run(x, [400], reference=10.0)  # 0.5 < 0.1 * 10.0
    assert np.all(a["valid"][100:]) and not np.any(b["valid"][100:])
    _, c = run(x, [400], reference=1.0, config=replace(load_config().phase, mask_min_amplitude=0.9))
    assert not np.any(c["valid"][100:])


def test_first_sample_of_the_stream_has_no_frequency():
    p = CausalPhase(load_config().phase, FS, 1.0)
    p.process(np.ones(p.delay))  # nothing ready yet
    first = p.process(np.ones(3))
    assert first.start == 0 and np.isnan(first.frequency_hz[0]) and not first.frequency_valid[0]
    assert np.all(np.isfinite(first.frequency_hz[1:]))
    second = p.process(np.ones(5))
    assert second.start == 3 and np.all(np.isfinite(second.frequency_hz))  # a chunk after the first has a predecessor


def test_outputs_of_the_past_do_not_depend_on_the_future():
    rng = np.random.default_rng(1)
    x = sine(12.0, 3000) + 0.05 * rng.standard_normal(3000)
    y = x.copy()
    y[2000:] = rng.standard_normal(1000) * 30
    _, r0 = run(x, [100])
    _, r1 = run(y, [100])
    k = 2000 - CausalPhase(load_config().phase, FS, 1.0).delay
    for name in FIELDS:
        assert np.array_equal(r0[name][:k], r1[name][:k], equal_nan=True), name


def test_empty_chunk_reset_and_errors():
    p = CausalPhase(load_config().phase, FS, 1.0)
    e = p.process([])
    assert len(e.phase) == 0 and e.valid.dtype == bool
    a = p.process(sine(10.0, 800))
    p.reset()
    b = p.process(sine(10.0, 800))
    assert np.array_equal(a.unwrapped, b.unwrapped) and a.start == b.start == 0
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(PhaseError):
            CausalPhase(load_config().phase, FS, bad)
    with pytest.raises(PhaseError):
        phase_from_iq([1.0, 2.0], [1.0], FS, 1.0)
    with pytest.raises(PhaseError):
        phase_from_iq([1.0, float("nan")], [1.0, 1.0], FS, 1.0)
    with pytest.raises(PhaseError):
        phase_from_iq([], [], FS, 1.0)


def test_offline_reference_through_the_same_function():
    x = sine(10.0, 1800)  # a whole number of periods, so the FFT reference has no edge leakage
    ref = analytic_reference(x)
    r = phase_from_iq(ref.i, ref.q, FS, 1.0)
    assert np.max(np.abs(r.amplitude[50:-50] - 1.0)) < 0.01 and np.all(r.valid[50:-50])
    assert np.max(np.abs(r.frequency_hz[50:-50] - 10.0)) < 0.1


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5, float("nan")])
def test_bad_mask_share_is_rejected(value):
    with pytest.raises(ConfigError):
        PhaseConfig(mask_min_amplitude=value)
