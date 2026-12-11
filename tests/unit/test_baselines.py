"""Phase 5, step 5.2: classical baselines (PCA, Isolation Forest, rule), design matrix, storage."""

import numpy as np
import pytest

from ecg_phase_ai.config import BaselineConfig, ConfigError, load_config
from ecg_phase_ai.features import build_cycle_set, normal_train_mask
from ecg_phase_ai.generator import generate_normal_ecg
from ecg_phase_ai.models import (
    AnomalyModel,
    IsolationForestModel,
    ModelError,
    PcaReconstruction,
    RuleBaseline,
    Standardizer,
    design_matrix,
    load_model,
    reference_rr,
    save_model,
    usable_rows,
)
from ecg_phase_ai.pipeline import extract_record_features

FS = 360.0


@pytest.fixture(scope="module")
def sets():
    cfg = load_config()
    out = []
    for seed in (11, 12, 13):
        sim = generate_normal_ecg(cfg, 60.0, heart_rate_bpm=70.0, seed=seed)
        x = sim.signal.astype(np.float64)
        table, meta = extract_record_features(cfg, FS, x)

        def labeler(starts, stops, r):
            n = len(r)
            return np.zeros(n, np.int8), np.zeros(n, np.int16), np.zeros(n, np.int8), np.full(n, "", dtype="U2")

        out.append(build_cycle_set(cfg, f"r{seed}", "synthetic", FS, x, table, meta, labeler=labeler))
    return cfg, out


def items_of(cs_list, pv=None):
    return [(cs, np.flatnonzero(normal_train_mask(cs, pv))) for cs in cs_list]


# ------------------------------------------------------------------ configuration and design matrix
def test_baseline_config_defaults_and_limits():
    c = load_config().baselines
    assert (c.pca_variance, c.forest_trees, c.forest_samples, c.rule_reference_s) == (0.95, 200, 256, 15.0)
    for bad in ({"pca_variance": 0.0}, {"pca_variance": 1.5}, {"forest_trees": 3}, {"forest_samples": 1}, {"rule_reference_s": 0.5}):
        with pytest.raises(ConfigError):
            BaselineConfig(**bad)


def test_design_matrix_columns(sets):
    _, ss = sets
    cs = ss[0]
    rows = np.flatnonzero(normal_train_mask(cs, "v1"))[:5]
    assert design_matrix(cs, rows, "a").shape == (5, 252 + 2)
    assert design_matrix(cs, rows, "b", "v1").shape == (5, 7 + 7 + 2)
    assert design_matrix(cs, rows, "c", "v2").shape == (5, 252 + 7 + 7 + 2)
    assert not np.isnan(design_matrix(cs, rows, "c")).any()


def test_standardizer_keeps_the_shape_of_the_window_and_constant_columns():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=(200, 6)) * [1, 2, 3, 4, 5, 6], np.ones((200, 2)), rng.normal(size=(200, 2)) * 10], axis=1)
    z = Standardizer(slice(0, 6)).fit(x).transform(x)
    assert np.allclose(z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(z[:, 6:8], 0)  # a constant column is not divided by zero
    assert np.allclose(z[:, 8:].std(axis=0), 1, atol=1e-9)
    assert np.std(z[:, :6]) == pytest.approx(1.0, abs=1e-9) and z[:, :6].std(axis=0)[5] > z[:, :6].std(axis=0)[0]  # one scale, the relative sizes stay
    with pytest.raises(ModelError):
        Standardizer(None).transform(x)


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("cls", [PcaReconstruction, IsolationForestModel])
@pytest.mark.parametrize("variant,pv", [("a", "v1"), ("b", "v2"), ("c", "v1")])
def test_models_score_perturbed_cycles_higher(sets, cls, variant, pv):
    cfg, ss = sets
    train, test = ss[:2], ss[2]
    model = cls(cfg.baselines, variant, pv, seed=3).fit(items_of(train, pv if variant != "a" else None))
    rows = np.flatnonzero(normal_train_mask(test, pv if variant != "a" else None))
    clean = model.score(test, rows)
    assert clean.shape == (len(rows),) and np.isfinite(clean).all()
    bad = test
    saved = bad.segments.copy(), bad.rr_next.copy(), bad.values[pv].copy()
    try:
        bad.segments[rows] = bad.segments[rows] * 3.0 + 1.0
        bad.rr_next[rows] = bad.rr_next[rows] * 2
        bad.values[pv][rows] = bad.values[pv][rows] * 5.0
        worse = model.score(bad, rows)
    finally:
        bad.segments[:], bad.rr_next[:], bad.values[pv][:] = saved
    assert np.median(worse) > np.median(clean)


def test_pca_is_deterministic_and_reports_its_components(sets):
    cfg, ss = sets
    a = PcaReconstruction(cfg.baselines, "a", seed=1).fit(items_of(ss[:2]))
    b = PcaReconstruction(cfg.baselines, "a", seed=1).fit(items_of(ss[:2]))
    rows = np.flatnonzero(normal_train_mask(ss[2]))
    assert np.array_equal(a.score(ss[2], rows), b.score(ss[2], rows))
    assert 1 <= a.metadata()["params"]["n_components"] <= 254
    assert a.metadata()["n_train_records"] == 2 and a.metadata()["window_n"] == 252 and a.metadata()["phase_variant"] is None


def test_isolation_forest_is_deterministic_with_the_seed(sets):
    cfg, ss = sets
    a = IsolationForestModel(cfg.baselines, "a", seed=5).fit(items_of(ss[:2]))
    b = IsolationForestModel(cfg.baselines, "a", seed=5).fit(items_of(ss[:2]))
    rows = np.flatnonzero(normal_train_mask(ss[2]))
    assert np.array_equal(a.score(ss[2], rows), b.score(ss[2], rows))


def test_rule_baseline_values(sets):
    cfg, ss = sets
    cs = ss[0]
    ref = reference_rr(cs, 15.0)
    assert 0.7 < ref < 1.0  # about 60 / 70 s
    rule = RuleBaseline(cfg.baselines).fit(items_of(ss[:1]))
    rows = np.flatnonzero(normal_train_mask(cs))
    clean = rule.score(cs, rows)
    assert np.median(clean) < 0.25  # a normal rhythm stays close to its reference
    saved = cs.rr_next.copy()
    try:
        cs.rr_next[rows] = (cs.rr_next[rows] * 2)
        doubled = rule.score(cs, rows)
    finally:
        cs.rr_next[:] = saved
    assert np.all(doubled >= 0.5) and np.median(doubled) > 0.8  # RR after the beat twice as long: deviation about 1
    amp = cs.segments.copy()
    try:
        cs.segments[rows] *= 3.0
        loud = rule.score(cs, rows)
    finally:
        cs.segments[:] = amp
    assert np.median(loud) > 1.5  # R three times the reference: deviation about 2


def test_a_model_refuses_wrong_input(sets):
    cfg, ss = sets
    model = PcaReconstruction(cfg.baselines, "c", "v1").fit(items_of(ss[:2], "v1"))
    bad_rows = np.flatnonzero(~ss[2].covered["v1"]) if (~ss[2].covered["v1"]).any() else None
    if bad_rows is not None and len(bad_rows):
        with pytest.raises(ModelError, match="no window or no phase features"):
            model.score(ss[2], bad_rows)
    other = ss[2]
    saved = other.fs
    try:
        other.fs = 250.0
        with pytest.raises(ModelError, match="expected 252 samples"):
            model.score(other, np.arange(3))
    finally:
        other.fs = saved
    with pytest.raises(ModelError, match="not fitted"):
        PcaReconstruction(cfg.baselines).score(ss[2], np.arange(3))
    with pytest.raises(ModelError, match="no training rows"):
        PcaReconstruction(cfg.baselines).fit([(ss[0], np.array([], dtype=int))])
    with pytest.raises(ModelError, match="input variant"):
        PcaReconstruction(cfg.baselines, "z")
    with pytest.raises(ModelError, match="phase variant"):
        PcaReconstruction(cfg.baselines, "b", "v3")


def test_usable_rows_follow_window_and_coverage(sets):
    _, ss = sets
    cs = ss[0]
    assert np.array_equal(usable_rows(cs, "a"), cs.window_ok)
    assert np.array_equal(usable_rows(cs, "b", "v2"), cs.window_ok & cs.covered["v2"])


# ------------------------------------------------------------------ storage
def test_save_and_load_roundtrip_and_metadata(sets, tmp_path):
    import json

    cfg, ss = sets
    model = IsolationForestModel(cfg.baselines, "c", "v2", seed=7).fit(items_of(ss[:2], "v2"))
    path = save_model(tmp_path / "m" / "iforest_c_v2", model, config=cfg, extra={"branch": "synthetic"})
    assert path.suffix == ".joblib" and path.with_suffix(".json").exists()
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["kind"] == "iforest" and meta["input_variant"] == "c" and meta["phase_variant"] == "v2" and meta["seed"] == 7
    assert meta["branch"] == "synthetic" and meta["train_records"] == ["r11", "r12"] and meta["window_n"] == 252 and "sklearn" in meta and "saved_at" in meta
    back = load_model(tmp_path / "m" / "iforest_c_v2")
    assert isinstance(back, AnomalyModel)
    rows = np.flatnonzero(normal_train_mask(ss[2], "v2"))
    assert np.array_equal(back.score(ss[2], rows), model.score(ss[2], rows))


def test_load_refuses_other_library_version_and_missing_file(sets, tmp_path):
    import json

    cfg, ss = sets
    save_model(tmp_path / "m", RuleBaseline(cfg.baselines).fit(items_of(ss[:1])), config=cfg)
    meta_path = tmp_path / "m.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["sklearn"] = "0.0.1"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ModelError, match="scikit-learn"):
        load_model(tmp_path / "m")
    with pytest.raises(ModelError, match="cannot read"):
        load_model(tmp_path / "nothing")
