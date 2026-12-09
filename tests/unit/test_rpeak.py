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
        {"localization": "median"},
        {"refine_window_s": 0.0},
        {"refine_window_s": 0.5},  # larger than the localization window
        {"energy_smooth_s": 0.0},
        {"confirm_window_s": -0.1},
        {"confirm_window_s": 0.3},  # longer than the refractory period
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


def _premature_errors(config):
    worst = 0
    for seed in range(3):
        rec = generate_anomalous_ecg(config, 150.0, severity="severe", n_events=3, types=["premature_beat"], seed=seed)
        tp, fn, fp = score(detect(config, rec.signal), rec.simulation.r_samples, len(rec.signal))
        worst = max(worst, fn + fp)
    return worst


def test_premature_beat_is_located_with_polarity_rule(cfg):
    config = replace(cfg, rpeak=replace(cfg.rpeak, localization="polarity", threshold_factor=0.25, refine_window_s=0.05))
    assert _premature_errors(config) <= 1


@pytest.mark.xfail(strict=True, reason="R-33: the energy rule (default since step 3.5, tuned on MIT-BIH train) misplaces R of the stylized premature beats of the generator")
def test_premature_beat_is_located_with_default_rule(cfg):
    assert _premature_errors(cfg) <= 1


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


@pytest.mark.parametrize("hr", [50.0, 100.0])
def test_energy_localization_on_normal_records(cfg, hr):
    config = replace(cfg, rpeak=replace(cfg.rpeak, localization="energy"))
    rec = generate_normal_ecg(config, 60.0, heart_rate_bpm=hr, seed=int(hr))
    beats = detect(config, rec.signal)
    tp, fn, fp = score(beats, rec.r_samples, len(rec.signal))
    assert fn == 0 and fp == 0, (hr, tp, fn, fp)


def test_energy_localization_is_chunk_invariant(cfg):
    config = replace(cfg, rpeak=replace(cfg.rpeak, localization="energy"))
    rec = generate_anomalous_ecg(config, 150.0, severity="moderate", n_events=3, seed=5)
    ref = [(b.sample, b.detected_at) for b in detect(config, rec.signal, sizes=(360,))]
    assert [(b.sample, b.detected_at) for b in detect(config, rec.signal, sizes=(7, 100, 5))] == ref


def test_energy_localization_follows_a_negative_qrs(cfg):
    """A record whose QRS points down (like MIT-BIH record 108): the position must be the negative peak."""
    config = replace(cfg, rpeak=replace(cfg.rpeak, localization="energy"))
    rec = generate_normal_ecg(config, 60.0, heart_rate_bpm=70.0, seed=3)
    beats = detect(config, -rec.signal)  # inverted signal
    tp, fn, fp = score(beats, rec.r_samples, len(rec.signal))
    assert fn == 0 and fp == 0, (tp, fn, fp)


def p_wave_signal(seconds=40.0, p_amplitude=0.9):
    """A narrow QRS every 0.8 s with a sharp P wave 130 ms before it (inside the refractory period of a wrong pick)."""
    n = int(seconds * FS)
    t = np.arange(n) / FS
    x = np.zeros(n)
    qrs = []
    k = 0
    while 1.0 + k * 0.8 < seconds - 1.0:
        c = 1.0 + k * 0.8
        qrs.append(int(round(c * FS)))
        amp = 0.15 if c < 6.0 else p_amplitude  # small P waves during the learning, sharp ones afterwards
        for centre, a, w in ((c, 1.0, 0.012), (c - 0.13, amp, 0.012), (c + 0.25, 0.3, 0.03)):
            x += a * np.exp(-0.5 * ((t - centre) / w) ** 2)
        k += 1
    return x, np.array(qrs)


def run_detector(rpeak_config, x, size=360):
    det = RPeakDetector(rpeak_config, FS)
    beats = []
    for i in range(0, len(x), size):
        beats += det.process(x[i : i + size])
    return beats


def test_sharp_p_wave_takes_the_beat_without_confirmation_and_not_with_it(cfg):
    """The failure seen in MIT-BIH record 222: the P wave is taken, the QRS 130 ms later is refused (refractory period)."""
    x, qrs = p_wave_signal()
    base = replace(cfg.rpeak, localization="energy", refine_window_s=0.08)

    def matched(config):
        found = np.array([b.sample for b in run_detector(config, x)])
        late = qrs[qrs > 8 * int(FS)]
        return sum(np.min(np.abs(found - q)) <= TOL for q in late), len(late)

    assert matched(base)[0] == 0  # shows that the scenario is a real failure
    ok, total = matched(replace(base, confirm_window_s=0.15))
    assert ok == total


def test_confirmation_is_chunk_invariant_and_causal(cfg):
    config = replace(cfg.rpeak, localization="energy", refine_window_s=0.08, confirm_window_s=0.15)
    x, _ = p_wave_signal()
    ref = [(b.sample, b.detected_at) for b in run_detector(config, x, 360)]
    assert len(ref) > 40
    for size in (1, 7, 100, 14400):
        assert [(b.sample, b.detected_at) for b in run_detector(config, x, size)] == ref, size
    k = 20 * int(FS)
    changed = x.copy()
    changed[k:] = np.random.default_rng(1).normal(0, 3, len(x) - k)
    a = [(b.sample, b.detected_at) for b in run_detector(config, changed, 360) if b.detected_at <= k]
    assert a == [r for r in ref if r[1] <= k]


def test_confirmation_costs_latency_but_not_accuracy_on_normal_records(cfg):
    rec = generate_normal_ecg(cfg, 60.0, heart_rate_bpm=70.0, seed=3)
    config = replace(cfg, rpeak=replace(cfg.rpeak, localization="energy", refine_window_s=0.08, confirm_window_s=0.15))
    beats = detect(config, rec.signal)
    tp, fn, fp = score(beats, rec.r_samples, len(rec.signal))
    assert fn == 0 and fp == 0
    base = detect(replace(cfg, rpeak=replace(cfg.rpeak, localization="energy", refine_window_s=0.08)), rec.signal)
    late = lambda bs: np.median([b.detected_at - b.sample for b in bs if b.sample > 4 * int(FS)])
    assert 0.05 * FS < late(beats) - late(base) <= 0.16 * FS  # the price of the window
