"""Step 4.4: variants of the phase representation V1 (wide band), V2 (narrow band), V3 (phase of the cardiac cycle)."""

from dataclasses import replace

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, PhaseConfig, load_config
from ecg_phase_ai.cycle_analysis import RPeak
from ecg_phase_ai.generator import generate_normal_ecg
from ecg_phase_ai.phase import CausalPhase, CausalPhaseVariant, CyclePhaseBuilder, NarrowBand, PhaseError, phase_reference_amplitude
from ecg_phase_ai.preprocessing import CausalFilter

FS = 360.0
FIELDS = ("i", "q", "amplitude", "phase", "unwrapped", "frequency_hz", "valid", "frequency_valid")


def ecg(seed=2, seconds=14.0, hr=70.0):
    cfg = load_config()
    rec = generate_normal_ecg(cfg, seconds, heart_rate_bpm=hr, seed=seed)
    x = CausalFilter(cfg.preprocessing, FS).process(np.asarray(rec.signal, dtype=np.float64)).signal
    return x, np.asarray(rec.r_samples, dtype=int)


def run(variant, x, sizes, reference=1.0):
    p = CausalPhaseVariant(load_config().phase, FS, reference, variant)
    pos, k, outs = 0, 0, []
    while pos < len(x):
        size = sizes[k % len(sizes)]
        out = p.process(x[pos : pos + size])
        if len(out.i):
            outs.append(out)
        pos += size
        k += 1
    return {f: np.concatenate([getattr(o, f) for o in outs]) for f in FIELDS}


def test_v1_is_exactly_the_wide_band_phase():
    x, _ = ecg()
    cfg = load_config().phase
    a = CausalPhase(cfg, FS, 1.0).process(x)
    b = CausalPhaseVariant(cfg, FS, 1.0, "v1").process(x)
    for f in FIELDS:
        assert np.array_equal(getattr(a, f), getattr(b, f), equal_nan=True), f


def test_narrow_band_passes_the_centre_and_stops_the_edges():
    cfg = load_config().phase
    n = 4000
    t = np.arange(n) / FS
    rms = lambda y: float(np.sqrt(np.mean(y[1000:] ** 2)))  # noqa: E731
    gains = {f: rms(NarrowBand(cfg, FS).process(np.sin(2 * np.pi * f * t))) / rms(np.sin(2 * np.pi * f * t)) for f in (1.0, 9.0, 40.0)}
    assert gains[9.0] > 0.9 and gains[1.0] < 0.25 and gains[40.0] < 0.25  # observed for 3-20 Hz: 1.00, 0.08, 0.18
    assert NarrowBand(cfg, FS).band_delay_s > 0


@pytest.mark.parametrize("sizes", [[1], [37], [360], [1, 100, 3, 999], [100000]])
def test_v2_does_not_depend_on_chunking(sizes):
    x, _ = ecg()
    r0 = run("v2", x, [100000])
    r1 = run("v2", x, sizes)
    for f in FIELDS:
        assert np.allclose(r0[f].astype(float), r1[f].astype(float), atol=1e-9, equal_nan=True), f


def test_v2_past_does_not_depend_on_the_future():
    rng = np.random.default_rng(3)
    x, _ = ecg()
    y = x.copy()
    y[3000:] = rng.standard_normal(len(y) - 3000) * 5
    r0, r1 = run("v2", x, [100]), run("v2", y, [100])
    k = 3000 - CausalPhaseVariant(load_config().phase, FS, 1.0, "v2").delay
    for f in FIELDS:
        assert np.array_equal(r0[f][:k], r1[f][:k], equal_nan=True), f


def test_v2_reset_gives_the_same_result_again():
    x, _ = ecg(seconds=6.0)
    p = CausalPhaseVariant(load_config().phase, FS, 1.0, "v2")
    a = p.process(x)
    p.reset()
    b = p.process(x)
    assert np.array_equal(a.phase, b.phase)


def test_v2_phase_of_a_sine_in_the_band_is_linear():
    t = np.arange(4000) / FS
    x = np.cos(2 * np.pi * 9.0 * t)
    r = CausalPhaseVariant(load_config().phase, FS, 1.0, "v2").process(x)
    good = slice(400, None)
    assert np.max(np.abs(r.amplitude[good] - np.median(r.amplitude[good]))) < 0.02
    assert np.max(np.abs(r.frequency_hz[good] - 9.0)) < 0.3


def test_reference_amplitude_of_the_variants():
    x, r = ecg(seconds=14.0)
    cfg = load_config().phase
    a1 = phase_reference_amplitude(cfg, FS, x, r, "v1")
    a2 = phase_reference_amplitude(cfg, FS, x, r, "v2")
    assert a1 > 0 and a2 > 0
    assert a2 < a1  # the narrow band keeps only a part of the QRS energy
    with pytest.raises(PhaseError):
        phase_reference_amplitude(cfg, FS, x, r[:2], "v1")
    with pytest.raises(PhaseError):
        phase_reference_amplitude(cfg, FS, x, r, "v3")


def test_unknown_variant_and_bad_band_are_rejected():
    with pytest.raises(PhaseError):
        CausalPhaseVariant(load_config().phase, FS, 1.0, "v9")
    with pytest.raises(PhaseError):
        NarrowBand(replace(load_config().phase, narrow_high_hz=200.0, narrow_low_hz=5.0), FS)
    with pytest.raises(PhaseError):
        NarrowBand(load_config().phase, 0.0)
    with pytest.raises(PhaseError):
        NarrowBand(load_config().phase, FS).process([1.0, float("nan")])
    with pytest.raises(ConfigError):
        PhaseConfig(narrow_low_hz=15.0, narrow_high_hz=5.0)
    with pytest.raises(ConfigError):
        PhaseConfig(narrow_order=0)


def test_v2_makes_the_t_wave_relatively_smaller_than_v1():
    x, r = ecg(seconds=14.0)
    cfg = load_config().phase
    beats = r[(r > 3 * FS) & (r < len(x) - 3 * FS)]

    def t_share(variant):
        out = CausalPhaseVariant(cfg, FS, 1.0, variant).process(x)
        qrs = np.median([out.amplitude[b - 10 : b + 10].max() for b in beats])
        t_wave = np.median([out.amplitude[b + int(0.18 * FS) : b + int(0.36 * FS)].max() for b in beats])
        return t_wave / qrs

    # on one synthetic record the T wave is relatively smaller in V2 than in V1, but the band does not remove it
    # (the measurement on train/val is evaluate_phase_variants.py), so only the direction is tested
    assert t_share("v2") < t_share("v1")


# ----------------------------------------------------------------- V3
def beat(sample, decided):
    return RPeak(sample=sample, detected_at=decided, mwi_value=1.0)


def test_cycle_phase_is_linear_from_zero_to_two_pi():
    segs = CyclePhaseBuilder().process([beat(100, 130), beat(400, 430), beat(650, 690)])
    assert [(s.start, s.end, s.known_at) for s in segs] == [(100, 400, 430), (400, 650, 690)]
    for s in segs:
        assert len(s.phase) == s.end - s.start
        assert s.phase[0] == 0.0 and np.all(np.diff(s.phase) > 0) and s.phase[-1] < 2 * np.pi
        assert np.allclose(np.diff(s.phase), 2 * np.pi / (s.end - s.start))


def test_cycle_phase_waits_for_the_next_beat_and_does_not_depend_on_how_beats_arrive():
    b = [beat(100, 130), beat(400, 430), beat(650, 690), beat(900, 930)]
    one = CyclePhaseBuilder()
    assert one.process(b[:1]) == []  # no phase before the second beat
    together = CyclePhaseBuilder().process(b)
    apart = []
    builder = CyclePhaseBuilder()
    for x in b:
        apart += builder.process([x])
    assert len(together) == len(apart) == 3
    for s, t in zip(together, apart):
        assert (s.start, s.end, s.known_at) == (t.start, t.end, t.known_at) and np.array_equal(s.phase, t.phase)


def test_cycle_phase_rejects_wrong_order_and_resets():
    builder = CyclePhaseBuilder()
    builder.process([beat(100, 130)])
    with pytest.raises(PhaseError):
        builder.process([beat(100, 140)])
    builder.reset()
    assert builder.process([beat(500, 520)]) == []
