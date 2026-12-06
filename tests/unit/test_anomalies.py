"""Step 2.3: injected pathological anomalies, labels and the injection log."""

import json
import math

import numpy as np
import pytest

from ecg_phase_ai.config import LEVELS, load_config
from ecg_phase_ai.generator import (
    KIND_CODES,
    PATHOLOGY_TYPES,
    SEVERITY_CODES,
    TYPE_CODES,
    GeneratorError,
    Morphology,
    generate_anomalous_ecg,
    generate_normal_ecg,
)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return load_config(tmp_path_factory.mktemp("empty"))  # defaults


def single(cfg, anomaly_type, severity, seed=5, duration=90.0):
    return generate_anomalous_ecg(cfg, duration, severity=severity, n_events=1, types=[anomaly_type], seed=seed)


def baseline(cfg, duration=90.0, seed=5):
    return generate_anomalous_ecg(cfg, duration, severity="mild", n_events=0, seed=seed)


# ---------- identity, determinism ----------

def test_zero_events_equals_normal_ecg(cfg):
    a = generate_anomalous_ecg(cfg, 40.0, severity="severe", n_events=0, seed=3)
    n = generate_normal_ecg(cfg, 40.0, seed=3)
    assert np.array_equal(a.signal, n.signal)
    assert a.events == ()
    assert not a.labels.kind.any()


def test_deterministic_in_seed(cfg):
    a = generate_anomalous_ecg(cfg, 120.0, severity="moderate", n_events=3, seed=8)
    b = generate_anomalous_ecg(cfg, 120.0, severity="moderate", n_events=3, seed=8)
    c = generate_anomalous_ecg(cfg, 120.0, severity="moderate", n_events=3, seed=9)
    assert np.array_equal(a.signal, b.signal)
    assert a.events == b.events
    assert a.events != c.events


def test_placement_does_not_depend_on_severity(cfg):
    kinds = [
        [(e.anomaly_type, e.first_beat, e.last_beat) for e in generate_anomalous_ecg(cfg, 120.0, severity=s, n_events=3, seed=3).events]
        for s in LEVELS
    ]
    assert kinds[0] == kinds[1] == kinds[2]


# ---------- placement rules and labels ----------

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_events_obey_placement_rules(cfg, seed):
    rec = generate_anomalous_ecg(cfg, 150.0, severity="moderate", n_events=3, seed=seed)
    a = cfg.anomalies
    events = rec.events
    assert len(events) == 3
    assert events[0].start_s >= a.min_normal_start_s - 0.5
    assert events[-1].end_s <= 150.0 - a.tail_s + 1e-6
    for left, right in zip(events, events[1:]):
        assert right.first_beat - left.last_beat - 1 >= a.gap_beats[0]
        assert right.start_sample > left.end_sample
    assert [e.event_id for e in events] == [1, 2, 3]


def test_labels_match_the_injection_log(cfg):
    rec = generate_anomalous_ecg(cfg, 150.0, severity="severe", n_events=3, seed=2)
    labels, n = rec.labels, len(rec.signal)
    assert labels.n_samples == n
    inside = np.zeros(n, dtype=bool)
    for e in rec.events:
        sl = slice(e.start_sample, e.end_sample)
        inside[sl] = True
        assert np.all(labels.kind[sl] == KIND_CODES["pathology"])
        assert np.all(labels.anomaly_type[sl] == TYPE_CODES[e.anomaly_type])
        assert np.all(labels.severity[sl] == SEVERITY_CODES["severe"])
        assert np.all(labels.event_id[sl] == e.event_id)
        assert e.is_injected and e.kind == "pathology"
        assert e.start_sample == round(e.start_s * rec.fs)
    assert not labels.kind[~inside].any()
    assert not labels.event_id[~inside].any()


def test_event_log_is_json_serializable(cfg):
    rec = generate_anomalous_ecg(cfg, 120.0, severity="moderate", n_events=3, seed=4)
    text = json.dumps([e.to_dict() for e in rec.events])
    assert json.loads(text)[0]["is_injected"] is True


def test_signal_is_unchanged_before_the_first_event(cfg):
    for anomaly_type in PATHOLOGY_TYPES:
        rec = single(cfg, anomaly_type, "severe")
        base = baseline(cfg)
        first = rec.events[0].first_beat
        cut = rec.simulation.r_samples[first - 1]  # all changes begin after the previous R peak
        assert np.array_equal(rec.signal[:cut], base.signal[:cut]), anomaly_type


# ---------- severity is monotonic for every type ----------

@pytest.mark.parametrize("anomaly_type", PATHOLOGY_TYPES)
def test_stronger_level_changes_the_signal_more(cfg, anomaly_type):
    base = baseline(cfg)
    deviations = []
    for severity in LEVELS:
        rec = single(cfg, anomaly_type, severity)
        e = rec.events[0]
        sl = slice(e.start_sample, min(e.end_sample + 3 * int(rec.fs), len(rec.signal)))
        deviations.append(float(np.sqrt(np.mean((rec.signal[sl] - base.signal[sl]) ** 2))))
    assert deviations[0] > 0.0
    assert deviations[0] < deviations[1] < deviations[2], deviations


# ---------- what each anomaly really does ----------

def test_rr_change_scales_the_intervals(cfg):
    rec = single(cfg, "rr_change", "moderate")
    base = baseline(cfg)
    e = rec.events[0]
    factor = e.params["rr_factor"]
    assert factor in (0.75, 1.25)
    n = e.last_beat - e.first_beat + 1
    got = rec.simulation.rr_s[e.first_beat : e.last_beat + 1]
    want = base.simulation.rr_s[e.first_beat : e.last_beat + 1] * factor
    assert len(got) == n
    assert np.allclose(got, want)


def test_premature_beat_is_early_and_followed_by_a_compensatory_pause(cfg):
    rec = single(cfg, "premature_beat", "moderate")
    base = baseline(cfg)
    e = rec.events[0]
    p = e.first_beat
    assert e.first_beat == e.last_beat
    r, r0 = rec.simulation.r_times_s, base.simulation.r_times_s
    assert r[p] < r0[p] - 0.1  # earlier
    assert r[p + 1] == pytest.approx(r0[p + 1], abs=1e-9)  # the pause makes up for it
    assert e.params["rr_before_s"] == pytest.approx(0.75 * base.simulation.rr_s[p - 1])
    # moderate level: p_scale = 0, so there is no P wave. The tail of the previous T wave is still falling
    # there, i.e. the window has no interior maximum, while the normal beat has a clear P peak.
    def has_interior_peak(record, beat, rr_before):
        k = record.simulation.r_samples[beat]
        centre = k - int(round(rr_before / 6.0 * record.fs))  # P is at -pi/3 of the cycle
        half = int(0.04 * record.fs)
        window = record.signal[centre - half : centre + half + 1]
        return 3 < int(np.argmax(window)) < len(window) - 4

    assert not has_interior_peak(rec, p, e.params["rr_before_s"])
    assert has_interior_peak(base, p, base.simulation.rr_s[p - 1])


def test_qrs_amplitude_follows_the_factor(cfg):
    rec = single(cfg, "qrs_amplitude", "severe")
    base = baseline(cfg)
    e = rec.events[0]
    factor = e.params["amplitude_factor"]
    k = (e.first_beat + e.last_beat) // 2
    peak = rec.signal[rec.simulation.r_samples[k]]
    ref = base.signal[base.simulation.r_samples[k]]
    assert peak / ref == pytest.approx(factor, rel=0.08)


def test_qrs_morphology_is_longer_with_the_same_height(cfg):
    rec = single(cfg, "qrs_morphology", "severe")
    base = baseline(cfg)
    e = rec.events[0]
    k = (e.first_beat + e.last_beat) // 2

    def height_and_qrs_duration(record):
        centre = record.simulation.r_samples[k]
        window = record.signal[centre - 80 : centre + 81]
        q = int(np.argmin(window[:80]))
        s = 81 + int(np.argmin(window[81:]))
        return float(window.max()), s - q

    h_a, d_a = height_and_qrs_duration(rec)
    h_b, d_b = height_and_qrs_duration(base)
    assert d_a / d_b == pytest.approx(e.params["qrs_width"], rel=0.2)  # about 2x longer at the severe level
    assert h_a == pytest.approx(h_b, rel=0.06)


def test_st_shift_is_added_exactly_in_the_st_segment(cfg):
    rec = single(cfg, "st_change", "severe")
    base = baseline(cfg)
    e = rec.events[0]
    shift = e.params["st_shift"]
    assert abs(shift) == pytest.approx(0.20)
    k = (e.first_beat + e.last_beat) // 2
    rr = base.simulation.rr_s[k]
    m = Morphology.default(60.0)
    # 0.85 rad after R lies on the flat part of the window, between the S wave and the T wave
    index = rec.simulation.r_samples[k] + int(round(0.85 / (2 * math.pi) * rr * rec.fs))
    assert rec.signal[index] - base.signal[index] == pytest.approx(shift, abs=1e-6)
    outside = rec.simulation.r_samples[e.first_beat - 3]
    assert rec.signal[outside] == base.signal[outside]


def test_missing_component_removes_the_wave(cfg):
    base = baseline(cfg)
    absent = single(cfg, "missing_component", "moderate")  # amplitude factor 0: only the neighbouring tails remain
    inverted = single(cfg, "missing_component", "severe")  # amplitude factor -1
    e = absent.events[0]
    assert e.params["amplitude_factor"] == 0.0
    assert inverted.events[0].params["amplitude_factor"] == -1.0
    assert inverted.events[0].params["component"] == e.params["component"]  # same seed, same wave
    k = (e.first_beat + e.last_beat) // 2
    theta = Morphology.default(60.0).theta[0 if e.params["component"] == "P" else 4]
    index = absent.simulation.r_samples[k] + int(round(theta / (2 * math.pi) * base.simulation.rr_s[k] * absent.fs))
    wave = base.signal[index] - absent.signal[index]  # contribution of the wave at its own angle
    assert wave > 0.15
    assert inverted.signal[index] - absent.signal[index] == pytest.approx(-wave, abs=0.04)  # mirrored


# ---------- validation ----------

def test_bad_arguments_are_rejected(cfg):
    with pytest.raises(GeneratorError, match="severity"):
        generate_anomalous_ecg(cfg, 60.0, severity="extreme")
    with pytest.raises(GeneratorError, match="n_events"):
        generate_anomalous_ecg(cfg, 60.0, severity="mild", n_events=-1)
    with pytest.raises(GeneratorError, match="unknown"):
        generate_anomalous_ecg(cfg, 60.0, severity="mild", types=["nonsense"])


def test_too_short_record_is_reported(cfg):
    with pytest.raises(GeneratorError, match="too short"):
        generate_anomalous_ecg(cfg, 45.0, severity="mild", n_events=6, seed=1)
