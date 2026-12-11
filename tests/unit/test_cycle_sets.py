"""Phase 5, step 5.1: cycle sets (window, labels, selection, inputs A/B/C, storage)."""

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, CyclesConfig, load_config
from ecg_phase_ai.datasets import MitbihRecord, window_label
from ecg_phase_ai.features import (
    LABEL_ARTIFACT,
    LABEL_NONE,
    LABEL_NORMAL,
    LABEL_PATHOLOGY,
    CycleSet,
    CycleSetError,
    assemble_input,
    build_cycle_set,
    context_indices,
    load_cycle_set,
    mitbih_labeler,
    mitbih_window_labels,
    normal_train_mask,
    ready_at,
    save_cycle_set,
    synthetic_window_labels,
)
from ecg_phase_ai.generator import generate_normal_ecg
from ecg_phase_ai.generator.labels import Labels
from ecg_phase_ai.pipeline import extract_record_features
from ecg_phase_ai.preprocessing import CausalFilter

FS = 360.0


@pytest.fixture(scope="module")
def built():
    cfg = load_config()
    sim = generate_normal_ecg(cfg, 40.0, heart_rate_bpm=75.0, seed=5)
    x = sim.signal.astype(np.float64)
    table, meta = extract_record_features(cfg, FS, x)

    def labeler(starts, stops, r):
        n = len(r)
        return np.zeros(n, np.int8), np.zeros(n, np.int16), np.zeros(n, np.int8), np.full(n, "", dtype="U2")

    cs = build_cycle_set(cfg, "rec", "synthetic", FS, x, table, meta, labeler=labeler)
    return cfg, x, table, meta, cs, labeler


# ------------------------------------------------------------------ configuration
def test_cycles_config_defaults_and_limits():
    c = load_config().cycles
    assert (c.pre_s, c.post_s) == (0.25, 0.45)
    for bad in ({"pre_s": 0.0}, {"pre_s": 1.5}, {"post_s": -0.1}, {"post_s": 2.5}):
        with pytest.raises(ConfigError):
            CyclesConfig(**bad)


# ------------------------------------------------------------------ window
def test_window_is_252_samples_with_r_at_index_90(built):
    cfg, x, table, meta, cs, _ = built
    assert (cs.pre_n, cs.post_n, cs.window_n) == (90, 162, 252)
    assert cs.segments.shape == (len(table.index), 252)
    filtered = CausalFilter(cfg.preprocessing, FS).process(x).signal
    k = int(np.flatnonzero(cs.window_ok)[5])
    r = int(table.r_sample[k])
    np.testing.assert_allclose(cs.segments[k], (filtered[r - 90:r + 162] / meta["reference_qrs_height"]).astype(np.float32), rtol=0, atol=1e-6)
    assert cs.qrs_height == meta["reference_qrs_height"]


def test_window_near_r_has_the_peak_of_a_normalised_qrs(built):
    _, _, _, _, cs, _ = built
    ok = cs.window_ok
    around_r = cs.segments[ok][:, 85:96]
    assert 0.5 < np.median(around_r.max(axis=1)) < 1.5  # divided by the reference R height: about 1


def test_windows_outside_the_record_are_marked_and_zero(built):
    _, x, table, _, cs, _ = built
    assert (~cs.window_ok).sum() >= 0
    outside = (table.r_sample - 90 < 0) | (table.r_sample + 162 > len(x))
    assert np.array_equal(~cs.window_ok, outside)
    assert not cs.segments[~cs.window_ok].any()


def test_window_does_not_use_samples_after_r_plus_post(built):
    cfg, x, table, meta, cs, labeler = built
    k = int(np.flatnonzero(cs.window_ok)[8])
    stop = int(table.r_sample[k]) + 162
    x2 = x.copy()
    x2[stop:] += 5.0  # the future is changed
    cs2 = build_cycle_set(cfg, "rec", "synthetic", FS, x2, table, meta, labeler=labeler)
    assert np.array_equal(cs.segments[k], cs2.segments[k])
    assert not np.array_equal(cs.segments[k + 1], cs2.segments[k + 1])  # a later cycle does see the change (the test can fail)


def test_ready_times_are_causal_and_ordered(built):
    _, _, table, _, cs, _ = built
    stop_last = table.r_sample + 162 - 1
    assert (cs.ready["a"] >= table.complete_at).all() and (cs.ready["a"] >= stop_last).all()
    for v in ("v1", "v2"):
        assert (cs.ready[f"b_{v}"] == table.ready_at[v]).all()
        assert (cs.ready[f"c_{v}"] >= cs.ready["a"]).all() and (cs.ready[f"c_{v}"] >= table.ready_at[v]).all()
    assert np.array_equal(ready_at(cs, "a"), cs.ready["a"]) and np.array_equal(ready_at(cs, "c", "v2"), cs.ready["c_v2"])


def test_stale_phase_features_are_refused(built):
    cfg, x, table, meta, _, labeler = built
    stale = {**meta, "hilbert_length": 101}
    with pytest.raises(CycleSetError, match="hilbert_length"):
        build_cycle_set(cfg, "rec", "synthetic", FS, x, table, stale, labeler=labeler)
    with pytest.raises(CycleSetError, match="sampling rate"):
        build_cycle_set(cfg, "rec", "synthetic", 250.0, x, table, meta, labeler=labeler)


# ------------------------------------------------------------------ labels
def _synthetic_record(kind, atype=None, sev=None):
    n = len(kind)
    labels = Labels(kind=np.asarray(kind, np.int8), anomaly_type=np.asarray(atype if atype is not None else np.zeros(n), np.int16),
                    severity=np.asarray(sev if sev is not None else np.zeros(n), np.int8), event_id=np.zeros(n, np.int16))

    class R:  # only .labels is used
        pass

    r = R()
    r.labels = labels
    return r


def test_synthetic_window_labels_artifact_beats_pathology_beats_normal():
    n = 1000
    kind = np.zeros(n, np.int8)
    atype = np.zeros(n, np.int16)
    sev = np.zeros(n, np.int8)
    kind[300:320], atype[300:320], sev[300:320] = 1, 2, 2  # pathology: premature beat, moderate
    kind[600:610], atype[600:610], sev[600:610] = 2, 103, 1  # artifact: muscle noise
    kind[310 + 200:315 + 200] = 0
    rec = _synthetic_record(kind, atype, sev)
    starts = np.array([0, 250, 590, 300, 900, 950, -5])
    stops = starts + 100
    r = starts + 50
    label, a, s = synthetic_window_labels(rec, starts, stops, r)
    assert list(label) == [LABEL_NORMAL, LABEL_PATHOLOGY, LABEL_ARTIFACT, LABEL_PATHOLOGY, LABEL_NORMAL, LABEL_NONE, LABEL_NONE]
    assert (a[1], s[1]) == (2, 2) and (a[2], s[2]) == (103, 1) and a[0] == 0
    both = _synthetic_record(np.r_[np.zeros(100, np.int8), np.ones(10, np.int8), np.full(10, 2, np.int8), np.zeros(80, np.int8)])
    assert synthetic_window_labels(both, np.array([90]), np.array([140]), np.array([115]))[0][0] == LABEL_ARTIFACT


def _mit(beats, symbols, noise=(), n=3000):
    return MitbihRecord(record_id="x", fs=FS, channel="MLII", signal=np.zeros(n), beat_samples=np.array(beats), beat_symbols=np.array(symbols),
                        noise_samples=np.array(noise, dtype=int), noise_symbols=np.array(["~"] * len(noise)))


def test_mitbih_window_labels_follow_the_strict_rule():
    rec = _mit([100, 400, 700, 1000, 1300], ["N", "N", "V", "N", "N"], noise=[1100])
    starts = np.array([0, 300, 600, 900, 1250, 1500, -10, 2950])
    stops = starts + 250
    label = mitbih_window_labels(rec, starts, stops)
    assert list(label) == [LABEL_NORMAL, LABEL_NORMAL, LABEL_PATHOLOGY, LABEL_ARTIFACT, LABEL_NORMAL, LABEL_NONE, LABEL_NONE, LABEL_NONE]
    rec2 = _mit([100, 400, 700, 1000, 1300], ["N", "N", "V", "N", "N"], noise=[1000])
    assert mitbih_window_labels(rec2, np.array([900]), np.array([1150]))[0] == LABEL_ARTIFACT


def test_mitbih_vectorised_labels_equal_the_window_label_function():
    rng = np.random.default_rng(1)
    beats = np.sort(rng.choice(np.arange(50, 49950), 120, replace=False))
    symbols = rng.choice(["N", "N", "N", "V", "L", "A"], 120)
    noise = np.sort(rng.choice(np.arange(50, 49950), 6, replace=False))
    rec = _mit(beats, symbols, noise, n=50000)
    starts = rng.integers(0, 49000, 400)
    stops = starts + 252
    names = {"normal": LABEL_NORMAL, "pathology": LABEL_PATHOLOGY, "artifact": LABEL_ARTIFACT, "empty": LABEL_NONE}
    expected = [names[window_label(rec, int(s), int(e))] for s, e in zip(starts, stops)]
    assert list(mitbih_window_labels(rec, starts, stops)) == expected


def test_mitbih_labeler_gives_the_symbol_of_the_nearest_beat_within_150_ms():
    rec = _mit([100, 400, 700], ["N", "V", "N"])
    label, atype, sev, sym = mitbih_labeler(rec, FS)(np.array([300]), np.array([550]), np.array([410]))
    assert sym[0] == "V" and atype[0] == 0 and sev[0] == 0
    assert mitbih_labeler(rec, FS)(np.array([1000]), np.array([1252]), np.array([1100]))[3][0] == ""


# ------------------------------------------------------------------ selecting rows and inputs
def _toy(index, label, window_ok=None, covered=True):
    n = len(index)
    z = np.zeros(n)
    cov = np.full(n, covered)
    return CycleSet(record_id="t", source="synthetic", fs=FS, pre_n=2, post_n=3, qrs_height=1.0, index=np.asarray(index), r_sample=np.arange(n) * 300,
                    rr_prev=np.full(n, 360), rr_next=np.full(n, 720), complete_at=z.astype(int), window_ok=np.ones(n, bool) if window_ok is None else np.asarray(window_ok),
                    segments=np.arange(n * 5, dtype=np.float32).reshape(n, 5), label=np.asarray(label, np.int8), anomaly_type=z.astype(np.int16),
                    severity=z.astype(np.int8), symbol=np.full(n, "", "U2"), covered={"v1": cov, "v2": ~cov},
                    values={v: np.tile(np.array([1, np.nan, 3, 4, 5, 6, 7.0]), (n, 1)) for v in ("v1", "v2")},
                    defined={v: np.tile(np.array([1, 0, 1, 1, 1, 1, 1], bool), (n, 1)) for v in ("v1", "v2")},
                    ready={"a": z.astype(int), "b_v1": z.astype(int), "b_v2": z.astype(int), "c_v1": z.astype(int), "c_v2": z.astype(int)})


def test_normal_train_mask_needs_clean_window_and_coverage():
    cs = _toy(range(6), [0, 0, 1, 0, 2, 0], window_ok=[1, 1, 1, 0, 1, 1])
    assert list(normal_train_mask(cs)) == [True, True, False, False, False, True]
    assert not normal_train_mask(cs, "v2").any() and list(normal_train_mask(cs, "v1")) == [True, True, False, False, False, True]


def test_context_indices_are_runs_of_consecutive_good_rows():
    cs = _toy([0, 1, 2, 3, 5, 6, 7, 8], [0] * 8)
    mask = np.array([1, 1, 1, 1, 1, 1, 0, 1], bool)
    assert context_indices(cs, 1, mask).ravel().tolist() == [0, 1, 2, 3, 4, 5, 7]
    assert context_indices(cs, 3, mask).tolist() == [[0, 1, 2], [1, 2, 3]]  # 3 -> 4 is a gap of the index, row 6 is bad
    assert context_indices(cs, 4, mask).tolist() == [[0, 1, 2, 3]]
    assert context_indices(cs, 9, mask).shape == (0, 9)
    with pytest.raises(ValueError):
        context_indices(cs, 0, mask)


def test_assemble_input_variants_and_context_axis():
    cs = _toy(range(4), [0] * 4)
    a = assemble_input(cs, np.array([0, 2]), "a")
    assert a.signal.shape == (2, 5) and a.features is None and a.mask is None and a.rr.shape == (2, 2)
    assert np.allclose(a.rr[0], [1.0, 2.0])  # seconds: 360 / 360 and 720 / 360
    b = assemble_input(cs, np.array([1]), "b")
    assert b.signal is None and b.features.shape == (1, 7) and b.features[0, 1] == 0.0 and b.mask[0].tolist() == [1, 0, 1, 1, 1, 1, 1]
    assert not np.isnan(b.features).any()
    c = assemble_input(cs, np.array([[0, 1, 2], [1, 2, 3]]), "c", "v2")
    assert c.signal.shape == (2, 3, 5) and c.features.shape == (2, 3, 7) and c.rr.shape == (2, 3, 2)
    with pytest.raises(ValueError):
        assemble_input(cs, [0], "d")
    with pytest.raises(ValueError):
        assemble_input(cs, [0], "a", "v3")


# ------------------------------------------------------------------ storage
def test_save_and_load_roundtrip(built, tmp_path):
    cfg, _, _, _, cs, _ = built
    path = save_cycle_set(tmp_path / "sets", cs, cfg)
    assert path.name == "rec_cycles.npz" and (tmp_path / "sets" / "rec_cycles.json").exists()
    back = load_cycle_set(tmp_path / "sets", "rec")
    assert (back.record_id, back.source, back.fs, back.pre_n, back.post_n, back.qrs_height) == (cs.record_id, cs.source, cs.fs, cs.pre_n, cs.post_n, cs.qrs_height)
    for name in ("index", "r_sample", "rr_prev", "rr_next", "complete_at", "window_ok", "segments", "label", "anomaly_type", "severity", "symbol"):
        assert np.array_equal(getattr(back, name), getattr(cs, name)), name
    for v in ("v1", "v2"):
        assert np.array_equal(back.covered[v], cs.covered[v]) and np.array_equal(back.defined[v], cs.defined[v])
        assert np.array_equal(back.values[v], cs.values[v], equal_nan=True)
    assert back.ready.keys() == cs.ready.keys() and all(np.array_equal(back.ready[k], cs.ready[k]) for k in cs.ready)
