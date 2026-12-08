"""Step 3.3: streaming R-peak detector."""

from dataclasses import replace

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, RPeakConfig, load_config
from ecg_phase_ai.cycle_analysis import RPeak, RPeakDetector
from ecg_phase_ai.generator import generate_anomalous_ecg, generate_artifact_ecg, generate_normal_ecg
from ecg_phase_ai.preprocessing import CausalFilter, PreprocessingError

FS = 360.0
TOL = int(round(0.05 * FS))


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return load_config(tmp_path_factory.mktemp("empty"))


def detect(cfg, x, sizes=(360,)):
    """Filter-held input -> detector, cut into chunks of the given sizes."""
    filt = CausalFilter(cfg.preprocessing, FS)
    det = RPeakDetector(cfg.rpeak, FS)
    beats, pos, i = [], 0, 0
    while pos < len(x):
        n = sizes[i % len(sizes)]
        out = filt.process(x[pos : pos + n])
        beats += det.process(out.raw)
        pos += n
        i += 1
    return beats


def score(beats, truth, n, margin_s=0.5):
    limit = n - int(margin_s * FS)
    truth = [t for t in truth if t < limit]
    found = [b.sample for b in beats if b.sample < limit]
    used, tp = set(), 0
    for t in truth:
        c = [(abs(f - t), j) for j, f in enumerate(found) if j not in used and abs(f - t) <= TOL]
        if c:
            used.add(min(c)[1])
            tp += 1
    return tp, len(truth) - tp, len(found) - tp


# ---------------------------------------------------------------- configuration
def test_shipped_yaml_equals_defaults(cfg):
    assert load_config().rpeak == cfg.rpeak == RPeakConfig()


@pytest.mark.parametrize(
    "change",
    [
        {"band_low_hz": 20.0},
        {"integration_window_s": 0.0},
        {"refractory_s": -0.1},
        {"learning_s": 0.0},
        {"threshold_factor": 1.5},
        {"rr_history": 0},
        {"buffer_s": 0.1},
    ],
)
def test_invalid_config_rejected(change):
    with pytest.raises(ConfigError):
        replace(RPeakConfig(), **change)


def test_band_above_nyquist_rejected(cfg):
    with pytest.raises(PreprocessingError):
        RPeakDetector(replace(cfg.rpeak, band_high_hz=100.0), 150.0)


# ---------------------------------------------------------------- accuracy
@pytest.mark.parametrize("hr", [50.0, 70.0, 100.0, 120.0])
def test_normal_records(cfg, hr):
    rec = generate_normal_ecg(cfg, 60.0, heart_rate_bpm=hr, seed=int(hr))
    beats = detect(cfg, rec.signal)
    tp, fn, fp = score(beats, rec.r_samples, len(rec.signal))
    assert fn == 0 and fp == 0, (hr, tp, fn, fp)
    errors = []
    for b in beats:
        t = rec.r_samples[np.argmin(np.abs(rec.r_samples - b.sample))]
        errors.append(abs(b.sample - t))
    assert np.percentile(errors, 95) <= 0.01 * FS  # 95% within 10 ms


def test_latency_is_positive_and_bounded(cfg):
    rec = generate_normal_ecg(cfg, 60.0, heart_rate_bpm=70.0, seed=3)
    beats = detect(cfg, rec.signal)
    late = [b.detected_at - b.sample for b in beats if b.detected_at > 2 * int(cfg.rpeak.learning_s * FS)]
    assert min(late) > 0
    assert np.median(late) < 0.15 * FS


@pytest.mark.parametrize("severity", ["mild", "severe"])
def test_pathology_records(cfg, severity):
    miss = extra = total = 0
    for seed in range(4):
        rec = generate_anomalous_ecg(cfg, 150.0, severity=severity, n_events=3, seed=seed)
        tp, fn, fp = score(detect(cfg, rec.signal), rec.simulation.r_samples, len(rec.signal))
        total += tp + fn
        miss += fn
        extra += fp
    assert miss <= 0.03 * total and extra <= 0.03 * total, (miss, extra, total)


def test_premature_beat_is_located(cfg):
    for seed in range(3):
        rec = generate_anomalous_ecg(cfg, 150.0, severity="severe", n_events=3, types=["premature_beat"], seed=seed)
        tp, fn, fp = score(detect(cfg, rec.signal), rec.simulation.r_samples, len(rec.signal))
        assert fn + fp <= 1, (seed, tp, fn, fp)


def test_noise_artifacts_do_not_break_detection(cfg):
    miss = extra = total = 0
    for seed in range(3):
        rec = generate_artifact_ecg(cfg, 90.0, severity="moderate", n_events=2, types=["baseline_wander", "powerline", "muscle_noise"], seed=seed)
        tp, fn, fp = score(detect(cfg, rec.signal), rec.simulation.r_samples, len(rec.signal))
        total += tp + fn
        miss += fn
        extra += fp
    assert miss <= 0.03 * total and extra <= 0.03 * total, (miss, extra, total)


# ---------------------------------------------------------------- streaming properties
def test_chunk_invariance(cfg):
    rec = generate_anomalous_ecg(cfg, 150.0, severity="moderate", n_events=3, seed=5)
    ref = [(b.sample, b.detected_at) for b in detect(cfg, rec.signal, sizes=(360,))]
    assert len(ref) > 40
    for sizes in ((1,), (7,), (100, 5, 700), (21600,)):
        assert [(b.sample, b.detected_at) for b in detect(cfg, rec.signal, sizes=sizes)] == ref, sizes


def test_causality(cfg):
    rec = generate_normal_ecg(cfg, 40.0, heart_rate_bpm=75.0, seed=9)
    x = rec.signal.copy()
    k = 20 * int(FS)
    changed = x.copy()
    changed[k:] = np.random.default_rng(0).normal(0, 3, len(x) - k)
    a = [(b.sample, b.detected_at) for b in detect(cfg, x) if b.detected_at <= k]
    b = [(b.sample, b.detected_at) for b in detect(cfg, changed) if b.detected_at <= k]
    assert a == b and len(a) > 10


def test_dropout_gives_no_beats_and_detector_recovers(cfg):
    rec = generate_normal_ecg(cfg, 60.0, heart_rate_bpm=70.0, seed=2)
    x = rec.signal.copy()
    a, b = 20 * int(FS), 30 * int(FS)
    x[a:b] = 0.0
    beats = detect(cfg, x)
    assert not [p for p in beats if a + int(0.5 * FS) < p.sample < b - int(0.5 * FS)]
    assert len([p for p in beats if p.sample > b + int(3 * FS)]) >= 20


def test_learning_phase_beats_are_reported_at_its_end(cfg):
    rec = generate_normal_ecg(cfg, 20.0, heart_rate_bpm=70.0, seed=4)
    beats = detect(cfg, rec.signal)
    learning = int(round(cfg.rpeak.learning_s * FS))
    early = [b for b in beats if b.sample < learning - int(0.3 * FS)]
    assert early and all(b.detected_at >= learning for b in early)


def test_empty_chunk_and_bad_input(cfg):
    det = RPeakDetector(cfg.rpeak, FS)
    assert det.process(np.empty(0)) == []
    with pytest.raises(PreprocessingError):
        det.process(np.zeros((2, 5)))
    with pytest.raises(PreprocessingError):
        det.process(np.array([0.0, np.nan, 1.0]))


def test_reset_restores_initial_behaviour(cfg):
    rec = generate_normal_ecg(cfg, 30.0, heart_rate_bpm=70.0, seed=6)
    det = RPeakDetector(cfg.rpeak, FS)
    filt = CausalFilter(cfg.preprocessing, FS)
    first = [(b.sample, b.detected_at) for b in det.process(filt.process(rec.signal).raw)]
    det.reset()
    filt.reset()
    second = [(b.sample, b.detected_at) for b in det.process(filt.process(rec.signal).raw)]
    assert first == second and len(first) > 20


def test_rpeak_is_immutable():
    with pytest.raises(Exception):
        RPeak(1, 2, 3.0).sample = 5  # type: ignore[misc]
