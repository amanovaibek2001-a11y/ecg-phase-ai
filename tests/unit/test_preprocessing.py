"""Steps 3.1 and 3.2: causal filters, amplitude normalization and signal quality."""

from dataclasses import replace

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, PreprocessingConfig, load_config
from ecg_phase_ai.pipeline import compute_reference
from ecg_phase_ai.generator import generate_anomalous_ecg, generate_artifact_ecg, generate_normal_ecg
from ecg_phase_ai.preprocessing import (
    CausalFilter,
    FrozenNormalizer,
    PreprocessingError,
    QualityAssessor,
    RollingNormalizer,
    design_sos,
    frequency_response,
    offline_reference,
    robust_center_scale,
)

FS = 360.0


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return load_config(tmp_path_factory.mktemp("empty"))


@pytest.fixture(scope="module")
def pre(cfg):
    return cfg.preprocessing


@pytest.fixture(scope="module")
def ecg(cfg):
    return generate_normal_ecg(cfg, 60.0, heart_rate_bpm=70.0, seed=1)


def run_chunks(filt, x, sizes):
    out, position, i = [], 0, 0
    while position < len(x):
        size = sizes[i % len(sizes)]
        out.append(filt.process(x[position : position + size]))
        position += size
        i += 1
    return (
        np.concatenate([o.signal for o in out]),
        np.concatenate([o.bad for o in out]),
        np.concatenate([o.raw for o in out]),
    )


# ---------------------------------------------------------------- configuration

def test_shipped_yaml_equals_defaults(cfg):
    assert load_config().preprocessing == cfg.preprocessing


@pytest.mark.parametrize(
    "changes",
    [
        {"highpass_hz": 0.0},
        {"highpass_hz": 10.0},
        {"highpass_order": 0},
        {"lowpass_hz": 0.4},  # not above the high-pass
        {"notch_q": 0.0},
        {"normalization": "median"},
        {"rolling_hop_s": 20.0, "rolling_window_s": 10.0},
        {"quality_sub_window_s": 5.0, "quality_block_s": 1.0},
        {"quality_flat_fraction_min": 0.0},
        {"quality_clip_run_s": 0.0},
        {"quality_hf_qrs_max": -1.0},
        {"notch_enabled": "yes"},
    ],
)
def test_bad_configuration_is_rejected(changes):
    with pytest.raises(ConfigError):
        replace(PreprocessingConfig(), **changes)


def test_filter_design_checks_the_sampling_rate(pre):
    with pytest.raises(PreprocessingError, match="Nyquist"):
        design_sos(pre, 60.0)  # 40 Hz low-pass is above 30 Hz
    with pytest.raises(PreprocessingError, match="Nyquist"):
        design_sos(replace(pre, notch_hz=50.0), 100.0)
    with pytest.raises(PreprocessingError):
        design_sos(pre, -1.0)


# ---------------------------------------------------------------- filters

def test_frequency_response(pre):
    freqs = [0.05, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    gain, delay = frequency_response(pre, FS, freqs)
    g = dict(zip(freqs, gain))
    assert g[0.05] < 0.05  # baseline wander removed
    assert g[1.0] > 0.9
    assert 0.98 < g[5.0] < 1.02 and 0.98 < g[10.0] < 1.02  # passband
    assert g[20.0] > 0.95
    assert g[50.0] < 0.02  # mains removed
    assert g[100.0] < 0.05  # high-frequency noise removed
    d = dict(zip(freqs, delay))
    assert all(0 < d[f] < 0.2 for f in (5.0, 10.0, 20.0))  # positive: the filter delays, it never predicts


def test_frequency_response_rejects_bad_grid(pre):
    with pytest.raises(PreprocessingError):
        frequency_response(pre, FS, [0.0, 10.0])
    with pytest.raises(PreprocessingError):
        frequency_response(pre, FS, [10.0])


def test_result_does_not_depend_on_chunk_size(pre, ecg):
    x = ecg.signal
    whole = CausalFilter(pre, FS).process(x).signal
    for sizes in ([1], [7], [18], [100, 3, 250], [len(x)]):
        out, _, _ = run_chunks(CausalFilter(pre, FS), x, sizes)
        assert np.allclose(out, whole, atol=1e-12, rtol=0), sizes


def test_empty_chunks_are_allowed(pre, ecg):
    f = CausalFilter(pre, FS)
    assert f.process([]).signal.shape == (0,)
    a = f.process(ecg.signal[:100]).signal
    assert f.process(np.empty(0)).signal.shape == (0,)
    b = f.process(ecg.signal[100:200]).signal
    whole = CausalFilter(pre, FS).process(ecg.signal[:200]).signal
    assert np.allclose(np.concatenate([a, b]), whole, atol=1e-12)


def test_output_does_not_depend_on_the_future(pre, ecg):
    x = ecg.signal.copy()
    k = 5000
    y1 = CausalFilter(pre, FS).process(x).signal
    x2 = x.copy()
    x2[k:] += np.random.default_rng(0).normal(0, 5, len(x) - k)
    y2 = CausalFilter(pre, FS).process(x2).signal
    assert np.array_equal(y1[:k], y2[:k])
    assert not np.allclose(y1[k:], y2[k:])


def test_start_without_a_step(pre):
    y = CausalFilter(pre, FS).process(np.full(2000, 5.0)).signal
    assert np.abs(y).max() < 1e-6  # constant input: no start-up transient, DC removed


def test_removes_mains_and_keeps_the_ecg_band(pre):
    t = np.arange(int(20 * FS)) / FS

    def rms_gain(freq):
        x = np.sin(2 * np.pi * freq * t)
        y = CausalFilter(pre, FS).process(x).signal[int(5 * FS) :]
        return y.std() / x[int(5 * FS) :].std()

    assert rms_gain(50.0) < 0.02
    assert 0.97 < rms_gain(10.0) < 1.03


def test_60_hz_mains_option(pre):
    cfg60 = replace(pre, notch_hz=60.0)
    t = np.arange(int(20 * FS)) / FS
    x = np.sin(2 * np.pi * 60.0 * t)
    y = CausalFilter(cfg60, FS).process(x).signal[int(5 * FS) :]
    assert y.std() < 0.02 * x.std()


def test_baseline_wander_is_removed(pre):
    t = np.arange(int(40 * FS)) / FS
    x = 1.0 * np.sin(2 * np.pi * 0.1 * t)
    y = CausalFilter(pre, FS).process(x).signal[int(10 * FS) :]
    assert np.abs(y).max() < 0.1


def test_ecg_shape_is_kept_with_a_small_delay(pre, ecg):
    x = ecg.signal
    y = CausalFilter(pre, FS).process(x).signal
    r = ecg.r_samples[(ecg.r_samples > 800) & (ecg.r_samples < len(x) - 800)]
    peak = np.mean([y[i - 3 : i + 25].max() for i in r])
    lag = np.mean([np.argmax(y[i - 3 : i + 25]) - 3 for i in r]) / FS
    assert 0.8 < peak < 1.0  # the 40 Hz low-pass trims the narrow R wave a little (measured about 0.87)
    assert 0.0 <= lag < 0.025  # delay of the R peak (measured about 10 ms)


def test_causal_output_follows_the_offline_reference(pre, ecg):
    x = ecg.signal
    causal = CausalFilter(pre, FS).process(x).signal
    ref = offline_reference(x, pre, FS)
    core = slice(int(10 * FS), len(x) - int(10 * FS))
    best = max(np.corrcoef(causal[core][lag:], ref[core][: len(ref[core]) - lag])[0, 1] for lag in range(0, 15))
    assert best > 0.95  # similar waveform once one common delay is removed (measured about 0.965; the delay depends on frequency)


def test_offline_reference_needs_enough_data(pre):
    with pytest.raises(PreprocessingError):
        offline_reference(np.zeros(10), pre, FS)


def test_bad_values_are_held_and_reported(pre, ecg):
    x = ecg.signal.copy()
    x[1000:1010] = np.nan
    x[2000] = np.inf
    x[3000:3003] = -np.inf
    out = CausalFilter(pre, FS).process(x)
    assert np.isfinite(out.signal).all() and np.isfinite(out.raw).all()
    assert out.bad.sum() == 14 and out.bad[1000] and out.bad[2000] and out.bad[3002]
    assert np.all(out.raw[1000:1010] == x[999])  # held from the past, never from the future
    assert out.raw[2000] == x[1999]
    ok = ~out.bad
    assert np.array_equal(out.raw[ok], x[ok])


def test_leading_bad_values_give_zeros_and_no_state(pre, ecg):
    x = np.concatenate(([np.nan] * 50, ecg.signal[:500]))
    f = CausalFilter(pre, FS)
    out = f.process(x)
    assert np.all(out.signal[:50] == 0.0) and out.bad[:50].all()
    assert not out.bad[50:].any()
    only_bad = CausalFilter(pre, FS).process([np.nan, np.inf])
    assert np.all(only_bad.signal == 0) and only_bad.bad.all()


def test_chunk_invariance_with_bad_values(pre, ecg):
    x = ecg.signal.copy()
    x[:30] = np.nan
    x[1000:1010] = np.nan
    a = CausalFilter(pre, FS).process(x)
    out, bad, raw = run_chunks(CausalFilter(pre, FS), x, [13])
    assert np.allclose(out, a.signal, atol=1e-12) and np.array_equal(bad, a.bad) and np.array_equal(raw, a.raw)


def test_chunk_must_be_one_dimensional(pre):
    with pytest.raises(PreprocessingError):
        CausalFilter(pre, FS).process(np.zeros((3, 3)))


def test_reset_restarts_the_filter(pre, ecg):
    f = CausalFilter(pre, FS)
    first = f.process(ecg.signal[:1000]).signal
    f.reset()
    again = f.process(ecg.signal[:1000]).signal
    assert np.array_equal(first, again)


# ---------------------------------------------------------------- normalization

def test_robust_center_and_scale():
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, 200_000)
    center, scale = robust_center_scale(x)
    assert abs(center - 3.0) < 0.02 and abs(scale - 2.0) < 0.03
    x[:2000] = 1e6  # 1 % of huge outliers
    c2, s2 = robust_center_scale(x)
    assert abs(c2 - center) < 0.05 and abs(s2 - scale) < 0.1
    with pytest.raises(PreprocessingError):
        robust_center_scale([1.0])
    with pytest.raises(PreprocessingError):
        robust_center_scale([np.nan, np.nan, 1.0])


def test_frozen_normalizer():
    n = FrozenNormalizer(1.0, 2.0)
    assert np.allclose(n.apply([1.0, 3.0, -1.0]), [0.0, 1.0, -1.0])
    with pytest.raises(PreprocessingError, match="flat"):
        FrozenNormalizer.from_reference(np.ones(100))
    for center, scale in ((0.0, 0.0), (0.0, -1.0), (np.nan, 1.0), (0.0, np.inf)):
        with pytest.raises(PreprocessingError):
            FrozenNormalizer(center, scale)


def amplitude_step_signal():
    t = np.arange(int(90 * FS)) / FS
    amp = np.where(t < 30.0, 1.0, 2.0)
    return amp * np.sin(2 * np.pi * 3.0 * t)


def test_frozen_keeps_an_amplitude_anomaly_visible_rolling_hides_it():
    x = amplitude_step_signal()
    frozen = FrozenNormalizer.from_reference(x[: int(20 * FS)]).apply(x)
    rolling = RollingNormalizer(FS, 10.0, 1.0).process(x)
    late = slice(int(70 * FS), int(90 * FS))
    early = slice(int(10 * FS), int(30 * FS))
    assert frozen[late].std() / frozen[early].std() == pytest.approx(2.0, rel=0.02)  # the anomaly stays
    assert rolling[late].std() / rolling[early].std() == pytest.approx(1.0, rel=0.05)  # the window adapted to it


def test_rolling_waits_for_the_first_hop():
    n = RollingNormalizer(FS, 10.0, 1.0)
    assert not n.ready
    out = n.process(np.sin(np.arange(int(3 * FS)) / 20.0))
    assert n.ready
    assert np.isnan(out[: int(FS)]).all() and np.isfinite(out[int(FS) :]).all()


def test_rolling_does_not_depend_on_chunk_size_and_the_future():
    x = np.random.default_rng(1).normal(0, 1, int(30 * FS)) * 3 + 2
    whole = RollingNormalizer(FS, 10.0, 1.0).process(x)
    for size in (1, 7, 100, 361):
        n = RollingNormalizer(FS, 10.0, 1.0)
        out = np.concatenate([n.process(x[i : i + size]) for i in range(0, len(x), size)])
        assert np.allclose(out, whole, atol=1e-12, equal_nan=True), size
    x2 = x.copy()
    x2[5000:] += 50.0
    other = RollingNormalizer(FS, 10.0, 1.0).process(x2)
    assert np.array_equal(whole[:5000], other[:5000], equal_nan=True)


def test_rolling_survives_a_flat_stretch():
    x = np.concatenate((np.sin(np.arange(int(12 * FS)) / 9.0), np.zeros(int(15 * FS))))
    out = RollingNormalizer(FS, 5.0, 1.0).process(x)
    assert not np.isinf(out).any()


def test_rolling_parameters_are_checked():
    with pytest.raises(PreprocessingError):
        RollingNormalizer(FS, 0.001, 0.001)
    with pytest.raises(PreprocessingError):
        RollingNormalizer(-1.0, 10.0, 1.0)
    with pytest.raises(PreprocessingError):
        RollingNormalizer(FS, 10.0, 1.0).process(np.zeros((2, 2)))


# ---------------------------------------------------------------- signal quality

def assess(pre, cfg_signal, sizes=(360,)):
    """Filter, fix the reference amplitude on the first 15 s, run the quality check."""
    f = CausalFilter(pre, FS)
    out = f.process(cfg_signal)
    ref = compute_reference(replace(load_config(), preprocessing=pre), FS, np.asarray(cfg_signal)[: int(15 * FS)])
    scale = ref.scale
    qa = QualityAssessor(pre, FS, ref.scale, qrs_height=ref.qrs_height)
    blocks, position, i = [], 0, 0
    while position < len(out.raw):
        size = sizes[i % len(sizes)]
        blocks += qa.process(out.raw[position : position + size], out.bad[position : position + size])
        position += size
        i += 1
    return blocks, scale


def test_clean_normal_records_are_not_flagged(cfg, pre):
    for seed in range(8):
        record = generate_normal_ecg(cfg, 60.0, heart_rate_bpm=55.0 + 5 * seed, hr_std_bpm=1.0, seed=seed)
        blocks, _ = assess(pre, record.signal)
        assert len(blocks) == 60
        assert all(b.ok for b in blocks), (seed, [b.reasons for b in blocks if not b.ok])


def test_pathology_is_rarely_a_quality_problem(cfg, pre):
    """Known limitation (R-31): in a record without noise, a very long flat stretch can look like lost signal.

    This happens with a missing P/T wave (type 6) and with severe slowing of the rhythm (type 1); other
    pathology (premature beat, QRS amplitude / morphology, ST change) is never flagged.
    """
    total = flagged = 0
    flagged_types = set()
    for severity in ("mild", "moderate", "severe"):
        for seed in (11, 12):
            record = generate_anomalous_ecg(cfg, 120.0, severity=severity, n_events=3, seed=seed)
            blocks, _ = assess(pre, record.signal)
            for b in blocks:
                sl = slice(b.start_sample, b.end_sample)
                if not np.any(record.labels.kind[sl] == 1):
                    continue
                total += 1
                if not b.ok:
                    flagged += 1
                    flagged_types |= set(int(t) for t in np.unique(record.labels.anomaly_type[sl])) - {0}
                    assert set(b.reasons) <= {"flat", "clipped"}
    assert total > 40
    assert flagged_types <= {1, 6}
    assert flagged / total < 0.15


def episode_blocks(record, blocks, code, min_inside=0.5):
    """Blocks that lie at least `min_inside` (default half) inside an artifact episode of this type."""
    chosen = []
    for b in blocks:
        sl = slice(b.start_sample, b.end_sample)
        if np.mean(record.labels.anomaly_type[sl] == code) >= min_inside:
            chosen.append(b)
    return chosen


@pytest.mark.parametrize(
    "artifact, code, reason, severity",
    [
        ("muscle_noise", 103, "noisy", "moderate"),
        ("muscle_noise", 103, "noisy", "severe"),
        ("powerline", 102, "noisy", "moderate"),
        ("powerline", 102, "noisy", "severe"),
        ("dropout", 104, "flat", "moderate"),
        ("dropout", 104, "flat", "severe"),
    ],
)
def test_clear_artifacts_are_flagged(cfg, pre, artifact, code, reason, severity):
    found = 0
    for seed in range(4):
        record = generate_artifact_ecg(cfg, 120.0, severity=severity, n_events=2, types=[artifact], seed=seed)
        blocks, _ = assess(pre, record.signal)
        # "flat" means every sub-window is flat (step 3.6): the edge blocks of a dropout, flat only in part, are not required
        inside = episode_blocks(record, blocks, code, min_inside=0.99 if reason == "flat" else 0.5)
        found += len(inside)
        if not inside and reason == "flat":
            continue  # a short dropout lies in no block entirely: the edge blocks are not required to be flagged
        assert inside, (artifact, seed)
        share = np.mean([reason in b.reasons for b in inside])
        # 0.85, not 0.9: the noise threshold hf/R 0.05 was chosen on real MIT-BIH train (0.4 % false alarms); on one synthetic
        # moderate-noise episode it flags 88 % of the blocks (0.04 would flag all, but 1.6 % of real normal blocks)
        assert share >= 0.85, (artifact, severity, seed, share)
    assert found >= (4 if reason == "flat" else 8)  # fewer whole blocks lie inside the short dropouts


def test_flat_line_with_noise_is_flat(cfg, pre):
    x = generate_normal_ecg(cfg, 60.0, seed=3).signal.copy()
    x[30 * 360 : 33 * 360] = np.random.default_rng(0).normal(0, 0.01, 3 * 360)
    blocks, _ = assess(pre, x)
    assert all("flat" in b.reasons for b in blocks[30:33])
    assert all(b.ok for b in blocks[:29])


def test_heavy_clipping_is_flagged(cfg, pre):
    x = generate_normal_ecg(cfg, 60.0, seed=3).signal
    clipped = np.clip(x, -0.1, 0.1)  # most of the waves sit on the rails
    blocks, _ = assess(pre, np.concatenate((x[: 15 * 360], clipped[15 * 360 :])))
    assert sum("clipped" in b.reasons for b in blocks[16:]) >= 25


def test_gaps_are_flagged(cfg, pre):
    x = generate_normal_ecg(cfg, 60.0, seed=3).signal.copy()
    x[20 * 360 + 10 : 20 * 360 + 12] = np.nan
    blocks, _ = assess(pre, x)
    assert blocks[20].reasons == ("gaps",)
    assert blocks[20].gap_fraction == pytest.approx(2 / 360)
    assert blocks[19].ok and blocks[21].ok


def test_blocks_do_not_depend_on_the_chunk_size(cfg, pre):
    record = generate_artifact_ecg(cfg, 120.0, severity="severe", n_events=3, seed=2)
    reference, _ = assess(pre, record.signal, sizes=(360,))
    for sizes in ((1,), (17,), (100, 5, 700), (45000,)):
        blocks, _ = assess(pre, record.signal, sizes=sizes)
        assert [(b.start_sample, b.end_sample, b.reasons) for b in blocks] == [
            (b.start_sample, b.end_sample, b.reasons) for b in reference
        ], sizes
        assert np.allclose([b.hf_qrs for b in blocks], [b.hf_qrs for b in reference], atol=1e-9)


def test_blocks_are_counted_from_sample_zero(cfg, pre):
    blocks, _ = assess(pre, generate_normal_ecg(cfg, 10.0, seed=1).signal)
    assert [(b.start_sample, b.end_sample) for b in blocks][:2] == [(0, 360), (360, 720)]


def test_quality_does_not_depend_on_units_and_offset(cfg, pre):
    record = generate_artifact_ecg(cfg, 90.0, severity="severe", n_events=2, types=["muscle_noise", "dropout"], seed=4)
    a, _ = assess(pre, record.signal)
    b, _ = assess(pre, record.signal * 1000.0 + 1024.0)  # like raw ADC counts
    assert [x.reasons for x in a] == [x.reasons for x in b]


def test_quality_input_is_checked(pre):
    with pytest.raises(PreprocessingError):
        QualityAssessor(pre, FS, 0.0, qrs_height=1.0)
    with pytest.raises(PreprocessingError):
        QualityAssessor(pre, FS, 1.0, qrs_height=0.0)
    with pytest.raises(PreprocessingError):
        QualityAssessor(pre, -1.0, 1.0, qrs_height=1.0)
    with pytest.raises(PreprocessingError):
        QualityAssessor(replace(pre, lowpass_hz=5.0, quality_sub_window_s=0.02), 20.0, 1.0, qrs_height=1.0)
    qa = QualityAssessor(pre, FS, 1.0, qrs_height=1.0)
    with pytest.raises(PreprocessingError):
        qa.process(np.zeros(5), np.zeros(4, dtype=bool))
    with pytest.raises(PreprocessingError, match="finite"):
        qa.process(np.array([1.0, np.nan]), np.zeros(2, dtype=bool))
    assert qa.process([], []) == []


def test_a_flat_baseline_is_not_clipping_but_a_rail_is(pre):
    """Clipping is a run of identical samples at the extreme, not a quiet baseline near the minimum (real records, step 3.6)."""
    rng = np.random.default_rng(1)
    t = np.arange(360) / 360.0
    qrs = np.exp(-(((t - 0.5) / 0.012) ** 2))
    quiet = np.round(qrs + 0.004 * rng.standard_normal(360), 3)  # quantized, a long quiet baseline at the minimum
    qa = QualityAssessor(pre, FS, 0.2, qrs_height=1.0)
    assert qa.process(quiet, np.zeros(360, dtype=bool))[0].reasons == ()
    rail = np.clip(np.sin(2 * np.pi * 2 * t), -0.5, 0.5)
    assert "clipped" in QualityAssessor(pre, FS, 0.2, qrs_height=1.0).process(rail, np.zeros(360, dtype=bool))[0].reasons


def test_flat_needs_every_subwindow_flat(pre):
    """A quiet half second next to a QRS is a slow rhythm, not a lost signal (MIT-BIH 113, 117; step 3.6)."""
    t = np.arange(360) / 360.0
    half = np.where(t < 0.5, np.exp(-(((t - 0.25) / 0.012) ** 2)), 0.0) + 0.005 * np.random.default_rng(3).standard_normal(360)  # a QRS in the first half, quiet baseline in the second
    qa = QualityAssessor(pre, FS, 0.2, qrs_height=1.0)
    assert qa.process(half, np.zeros(360, dtype=bool))[0].reasons == ()
    assert "flat" in QualityAssessor(pre, FS, 0.2, qrs_height=1.0).process(np.zeros(360) + 0.3, np.zeros(360, dtype=bool))[0].reasons
