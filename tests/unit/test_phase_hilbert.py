"""Step 4.1: causal Hilbert transformer (FIR type III) and its offline reference."""

from dataclasses import replace

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, PhaseConfig, load_config
from ecg_phase_ai.generator import generate_normal_ecg
from ecg_phase_ai.phase import CausalHilbert, PhaseError, analytic_reference, design_hilbert

FS = 360.0


def sine(f, n=4000, phase=0.0):
    t = np.arange(n) / FS
    return np.cos(2 * np.pi * f * t + phase)


def run(config, x, sizes):
    """Feed x in chunks of the given sizes (cycled); return (start, i, q) of the whole output."""
    h = CausalHilbert(config, FS)
    pos, k, starts, parts_i, parts_q = 0, 0, [], [], []
    while pos < len(x):
        size = sizes[k % len(sizes)]
        out = h.process(x[pos : pos + size])
        if len(out.i):
            starts.append(out.start)
            parts_i.append(out.i)
            parts_q.append(out.q)
        pos += size
        k += 1
    return starts[0], np.concatenate(parts_i), np.concatenate(parts_q), starts


def test_coefficients_are_antisymmetric_with_zero_even_taps():
    for length in (51, 101, 201):
        g = design_hilbert(length)
        d = (length - 1) // 2
        k = np.arange(length) - d
        assert np.allclose(g, -g[::-1])  # antisymmetric around the centre
        assert np.all(g[k % 2 == 0] == 0.0)  # zero at even offsets, centre included
        assert np.all(g[(k % 2 != 0) & (k > 0)] > 0)


@pytest.mark.parametrize("length", [10, 100, 2, -5, 51.5])
def test_even_or_bad_length_is_rejected(length):
    with pytest.raises(PhaseError):
        design_hilbert(length)


def test_delay_matches_the_length():
    for length, delay_s in ((51, 25 / FS), (101, 50 / FS), (201, 100 / FS)):
        h = CausalHilbert(PhaseConfig(hilbert_length=length), FS)
        assert h.delay == (length - 1) // 2 and h.delay_s == pytest.approx(delay_s) and h.settled_from == h.delay


def test_in_phase_is_the_input_and_the_last_samples_are_not_output_yet():
    cfg = load_config().phase
    x = sine(10.0)
    h = CausalHilbert(cfg, FS)
    out = h.process(x)
    assert out.start == 0 and len(out.i) == len(x) - h.delay  # D samples are still waiting for the future
    assert np.array_equal(out.i, x[: len(out.i)])


def test_quadrature_of_a_cosine_is_the_sine_in_the_band():
    cfg = load_config().phase
    h = CausalHilbert(cfg, FS)
    for f in (10.0, 20.0, 40.0):
        h.reset()
        out = h.process(sine(f))
        m = out.start + np.arange(len(out.q))
        good = slice(h.settled_from + 10, None)
        assert np.max(np.abs(out.q[good] - np.sin(2 * np.pi * f * m[good] / FS))) < 0.01


def test_amplitude_and_phase_on_sines_against_the_reference():
    cfg = load_config().phase
    for f in (10.0, 20.0, 40.0):
        x = sine(f, phase=0.7)
        h = CausalHilbert(cfg, FS)
        out = h.process(x)
        ref = analytic_reference(x)
        s = slice(200, len(out.i) - 200)  # away from both ends, where the FFT reference is also distorted
        z, zr = out.i[s] + 1j * out.q[s], ref.i[: len(out.i)][s] + 1j * ref.q[: len(out.i)][s]
        assert np.max(np.abs(np.abs(z) - 1.0)) < 0.01
        assert np.max(np.abs(np.angle(z * np.conj(zr)))) < 0.02  # phase difference to the reference, rad


@pytest.mark.parametrize("sizes", [[1], [7], [50, 51], [360], [1, 100, 3, 999], [100000]])
def test_result_does_not_depend_on_chunking(sizes):
    cfg = load_config().phase
    x = generate_normal_ecg(load_config(), 10.0, heart_rate_bpm=70.0, seed=1).signal
    s0, i0, q0, _ = run(cfg, x, [100000])
    s1, i1, q1, _ = run(cfg, x, sizes)
    assert s0 == s1 == 0
    assert np.allclose(i0, i1, atol=1e-12) and np.allclose(q0, q1, atol=1e-12)


def test_outputs_of_the_past_do_not_depend_on_the_future():
    cfg = load_config().phase
    rng = np.random.default_rng(0)
    x = rng.standard_normal(3000)
    y = x.copy()
    y[2000:] = rng.standard_normal(1000) * 50
    _, i0, q0, _ = run(cfg, x, [100])
    _, i1, q1, _ = run(cfg, y, [100])
    d = CausalHilbert(cfg, FS).delay
    # the output for time m needs samples up to m + D: all outputs with m + D < 2000 are identical
    k = 2000 - d
    assert np.array_equal(i0[:k], i1[:k]) and np.array_equal(q0[:k], q1[:k])
    assert not np.array_equal(q0[k:], q1[k:])


def test_start_indices_are_contiguous_across_chunks():
    cfg = load_config().phase
    h = CausalHilbert(cfg, FS)
    d = h.delay
    first = h.process(np.ones(d - 5))  # not enough yet for a single output
    assert len(first.i) == 0 and len(first.q) == 0
    second = h.process(np.ones(10))
    assert second.start == 0 and len(second.i) == 5
    third = h.process(np.ones(7))
    assert third.start == 5 and len(third.i) == 7


def test_start_is_distorted_and_is_marked():
    """The first D outputs use zeros as history: for a signal far from zero they differ clearly from later ones."""
    cfg = load_config().phase
    h = CausalHilbert(cfg, FS)
    x = np.full(1000, 5.0)  # a constant has Hilbert transform 0; the zero history makes the start wrong
    out = h.process(x)
    assert np.max(np.abs(out.q[: h.settled_from])) > 0.1
    assert np.max(np.abs(out.q[h.settled_from + 5 :])) < 1e-9  # a constant has no quadrature: exactly zero once settled


def test_empty_chunk_and_reset():
    cfg = load_config().phase
    h = CausalHilbert(cfg, FS)
    empty = h.process([])
    assert len(empty.i) == 0 and len(empty.q) == 0
    x = sine(10.0, 600)
    a = h.process(x)
    h.reset()
    b = h.process(x)
    assert np.array_equal(a.q, b.q) and a.start == b.start == 0


def test_bad_input_is_refused():
    h = CausalHilbert(load_config().phase, FS)
    with pytest.raises(PhaseError):
        h.process([1.0, float("nan")])
    with pytest.raises(PhaseError):
        h.process([[1.0, 2.0]])
    with pytest.raises(PhaseError):
        CausalHilbert(load_config().phase, 0.0)
    with pytest.raises(PhaseError):
        analytic_reference([1.0])


def test_kaiser_window_works_and_differs():
    x = sine(15.0)
    base = load_config().phase
    _, _, q_h, _ = run(base, x, [500])
    _, _, q_k, _ = run(replace(base, window="kaiser"), x, [500])
    assert not np.allclose(q_h, q_k)
    m = np.arange(len(q_k))
    assert np.max(np.abs(q_k[100:] - np.sin(2 * np.pi * 15.0 * m[100:] / FS))) < 0.01


@pytest.mark.parametrize("kwargs", [{"hilbert_length": 100}, {"hilbert_length": 5}, {"hilbert_length": 1003},
                                    {"hilbert_length": 101.0}, {"window": "hann"}, {"kaiser_beta": -1.0}])
def test_bad_phase_config_is_rejected(kwargs):
    with pytest.raises(ConfigError):
        PhaseConfig(**kwargs)


def test_default_config_is_loaded_from_yaml():
    cfg = load_config()
    assert cfg.phase == PhaseConfig()
