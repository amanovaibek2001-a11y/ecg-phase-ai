"""Step 2.4: technical artifacts, their labels and background noise."""

import json

import numpy as np
import pytest

from ecg_phase_ai.config import LEVELS, load_config
from ecg_phase_ai.generator import (
    ARTIFACT_TYPES,
    KIND_CODES,
    SEVERITY_CODES,
    TYPE_CODES,
    GeneratorError,
    add_artifacts,
    add_background_noise,
    generate_anomalous_ecg,
    generate_artifact_ecg,
)
from ecg_phase_ai.generator.artifacts import _choose_start, _free_intervals, _taper


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return load_config(tmp_path_factory.mktemp("empty"))


@pytest.fixture(scope="module")
def clean(cfg):
    return generate_anomalous_ecg(cfg, 120.0, severity="mild", n_events=0, seed=5)


def one(cfg, record, artifact_type, severity, seed=5):
    return add_artifacts(cfg, record, severity=severity, n_events=1, types=[artifact_type], seed=seed)


def diff_in_event(new, old):
    e = [x for x in new.events if x.kind == "artifact"][0]
    sl = slice(e.start_sample, e.end_sample)
    return e, sl, new.signal[sl] - old.signal[sl]


def dominant_frequency(x, fs):
    n = len(x) * 8  # zero padding for a finer frequency grid
    spectrum = np.abs(np.fft.rfft(x - x.mean(), n=n))
    return float(np.fft.rfftfreq(n, 1.0 / fs)[int(np.argmax(spectrum))])


# ---------- general behaviour ----------

def test_zero_events_returns_the_record(cfg, clean):
    assert add_artifacts(cfg, clean, severity="mild", n_events=0) is clean


def test_deterministic_in_seed(cfg, clean):
    a = add_artifacts(cfg, clean, severity="moderate", n_events=3, seed=2)
    b = add_artifacts(cfg, clean, severity="moderate", n_events=3, seed=2)
    c = add_artifacts(cfg, clean, severity="moderate", n_events=3, seed=3)
    assert np.array_equal(a.signal, b.signal) and a.events == b.events
    assert a.events != c.events


def test_artifact_labels_are_not_pathology(cfg, clean):
    rec = add_artifacts(cfg, clean, severity="severe", n_events=3, seed=4)
    assert len(rec.events) == 3
    for e in rec.events:
        sl = slice(e.start_sample, e.end_sample)
        assert e.kind == "artifact" and e.is_injected
        assert e.first_beat is None and e.last_beat is None
        assert np.all(rec.labels.kind[sl] == KIND_CODES["artifact"])
        assert np.all(rec.labels.anomaly_type[sl] == TYPE_CODES[e.anomaly_type])
        assert np.all(rec.labels.severity[sl] == SEVERITY_CODES["severe"])
        assert np.all(rec.labels.event_id[sl] == e.event_id)
    assert not (rec.labels.kind == KIND_CODES["pathology"]).any()
    assert json.loads(json.dumps([e.to_dict() for e in rec.events]))[0]["first_beat"] is None


def test_signal_is_untouched_outside_the_episodes(cfg, clean):
    rec = add_artifacts(cfg, clean, severity="severe", n_events=3, seed=4)
    outside = np.ones(len(rec.signal), dtype=bool)
    for e in rec.events:
        outside[e.start_sample : e.end_sample] = False
    assert np.array_equal(rec.signal[outside], clean.signal[outside])
    assert np.array_equal(rec.labels.kind[outside], clean.labels.kind[outside])


def test_placement_respects_margins_and_edges(cfg, clean):
    rec = add_artifacts(cfg, clean, severity="moderate", n_events=4, seed=6)
    a, margin = cfg.anomalies, cfg.artifacts.margin_s
    events = sorted(rec.events, key=lambda e: e.start_s)
    assert events[0].start_s >= a.min_normal_start_s - 1e-6
    assert events[-1].end_s <= len(rec.signal) / rec.fs - a.tail_s + 1e-6
    for left, right in zip(events, events[1:]):
        assert right.start_s - left.end_s >= margin - 1.0 / rec.fs


def test_pathology_labels_are_kept_and_not_overlapped(cfg):
    base = generate_anomalous_ecg(cfg, 150.0, severity="moderate", n_events=2, seed=3)
    rec = add_artifacts(cfg, base, severity="moderate", n_events=3, seed=3)
    assert rec.events[: len(base.events)] == base.events
    assert [e.event_id for e in rec.events] == [1, 2, 3, 4, 5]
    pathology_mask = base.labels.kind == KIND_CODES["pathology"]
    assert np.array_equal(rec.labels.kind[pathology_mask], base.labels.kind[pathology_mask])
    for art in rec.events[len(base.events):]:
        for path in base.events:
            gap = max(art.start_s - path.end_s, path.start_s - art.end_s)
            assert gap >= cfg.artifacts.margin_s - 1.0 / rec.fs


# ---------- what each artifact really does ----------

def test_baseline_wander_is_a_slow_sinusoid(cfg, clean):
    rec = one(cfg, clean, "baseline_wander", "severe")
    e, sl, diff = diff_in_event(rec, clean)
    assert 0.1 <= dominant_frequency(diff, rec.fs) <= 0.4
    assert np.abs(diff).max() <= e.params["amplitude"] + 1e-12
    assert np.abs(diff).max() > 0.5 * e.params["amplitude"]


@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_powerline_has_the_mains_frequency(clean, mains, tmp_path):
    config = load_config(tmp_path, overrides={"artifacts": {"powerline_hz": mains}})
    rec = one(config, clean, "powerline", "moderate")
    e, sl, diff = diff_in_event(rec, clean)
    assert dominant_frequency(diff, rec.fs) == pytest.approx(mains, abs=0.3)
    ramp = int(0.5 * rec.fs)  # the fade-in and fade-out are not part of the steady amplitude
    steady = diff[ramp:-ramp]
    assert np.sqrt(np.mean(steady**2)) == pytest.approx(e.params["amplitude"] / np.sqrt(2.0), rel=0.02)


def test_powerline_above_nyquist_is_rejected(clean, tmp_path):
    config = load_config(tmp_path, overrides={"artifacts": {"powerline_hz": 200.0}})
    with pytest.raises(GeneratorError, match="Nyquist"):
        one(config, clean, "powerline", "mild")


def test_muscle_noise_has_the_requested_rms_and_band(cfg, clean):
    rec = one(cfg, clean, "muscle_noise", "moderate")
    e, sl, diff = diff_in_event(rec, clean)
    expected = e.params["rms"] * np.sqrt(np.mean(_taper(len(diff), rec.fs) ** 2))
    assert np.sqrt(np.mean(diff**2)) == pytest.approx(expected, rel=0.05)
    power = np.abs(np.fft.rfft(diff)) ** 2
    f = np.fft.rfftfreq(len(diff), 1.0 / rec.fs)
    low, high = e.params["band_hz"]
    assert power[(f >= low - 1) & (f <= high + 1)].sum() / power.sum() > 0.97


def test_dropout_is_a_flat_line_of_the_level_duration(cfg, clean):
    for severity, duration in (("mild", 0.5), ("moderate", 1.5), ("severe", 4.0)):
        rec = one(cfg, clean, "dropout", severity)
        e, sl, _ = diff_in_event(rec, clean)
        assert np.all(rec.signal[sl] == 0.0)
        assert (e.end_sample - e.start_sample) / rec.fs == pytest.approx(duration, abs=1.0 / rec.fs)
        assert e.params["duration_s"] == pytest.approx(duration, abs=1.0 / rec.fs)


def test_saturation_clips_at_the_limit(cfg, clean):
    rec = one(cfg, clean, "saturation", "severe")
    e, sl, _ = diff_in_event(rec, clean)
    limit = e.params["limit"]
    assert np.abs(rec.signal[sl]).max() <= limit + 1e-12
    assert np.abs(rec.signal[sl]).max() == pytest.approx(limit)  # R peaks are cut
    unclipped = np.abs(clean.signal[sl]) <= limit
    assert np.array_equal(rec.signal[sl][unclipped], clean.signal[sl][unclipped])


@pytest.mark.parametrize("artifact_type", ARTIFACT_TYPES)
def test_stronger_level_disturbs_the_signal_more(cfg, clean, artifact_type):
    energy = []
    for severity in LEVELS:
        rec = one(cfg, clean, artifact_type, severity)
        energy.append(float(np.sum((rec.signal - clean.signal) ** 2)))
    assert 0.0 < energy[0] < energy[1] < energy[2], energy


# ---------- convenience, noise, validation ----------

def test_generate_artifact_ecg_has_only_artifacts(cfg):
    rec = generate_artifact_ecg(cfg, 120.0, severity="moderate", n_events=3, seed=7)
    assert len(rec.events) == 3 and all(e.kind == "artifact" for e in rec.events)
    assert not (rec.labels.kind == KIND_CODES["pathology"]).any()


def test_background_noise_has_the_requested_level(cfg, clean):
    noisy = add_background_noise(cfg, clean, rms=0.05, seed=1)
    assert np.std(noisy.signal - clean.signal) == pytest.approx(0.05, rel=0.03)
    assert noisy.background_noise_rms == 0.05
    assert np.array_equal(noisy.labels.kind, clean.labels.kind)
    again = add_background_noise(cfg, clean, rms=0.05, seed=1)
    assert np.array_equal(noisy.signal, again.signal)
    assert add_background_noise(cfg, clean, rms=0.0) is clean  # off by default
    with pytest.raises(GeneratorError):
        add_background_noise(cfg, clean, rms=-1.0)


def test_bad_arguments_and_no_room(cfg, clean):
    with pytest.raises(GeneratorError, match="severity"):
        add_artifacts(cfg, clean, severity="huge")
    with pytest.raises(GeneratorError, match="unknown"):
        add_artifacts(cfg, clean, severity="mild", types=["spark"])
    with pytest.raises(GeneratorError, match="n_events"):
        add_artifacts(cfg, clean, severity="mild", n_events=-2)
    short = generate_anomalous_ecg(cfg, 20.0, severity="mild", n_events=0, seed=1)
    with pytest.raises(GeneratorError, match="no room"):
        add_artifacts(cfg, short, severity="mild", n_events=1, types=["baseline_wander"])


def test_free_interval_helpers():
    free = _free_intervals(10.0, 100.0, [(20.0, 30.0), (50.0, 60.0)], margin=2.0)
    assert free == [(10.0, 18.0), (32.0, 48.0), (62.0, 100.0)]
    rng = np.random.default_rng(1)
    for _ in range(200):
        start = _choose_start(rng, free, 15.0)
        assert any(a <= start and start + 15.0 <= b for a, b in free)
    assert _choose_start(rng, free, 50.0) is None
