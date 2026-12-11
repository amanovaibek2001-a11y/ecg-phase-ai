"""Phase 5, step 5.6: metadata of saved models, compatibility check at loading, thresholds in the metadata."""

import json

import numpy as np
import pytest

from ecg_phase_ai.config import load_config
from ecg_phase_ai.features import build_cycle_set, normal_train_mask
from ecg_phase_ai.generator import generate_normal_ecg
from ecg_phase_ai.models import (
    IsolationForestModel,
    ModelError,
    PcaReconstruction,
    RuleBaseline,
    compatibility_problems,
    load_model_checked,
    read_metadata,
    read_thresholds,
    save_model,
    write_thresholds,
)
from ecg_phase_ai.models.metadata import INPUT_SECTIONS, SCHEMA_VERSION, config_snapshot, section_hashes
from ecg_phase_ai.pipeline import extract_record_features

FS = 360.0


@pytest.fixture(scope="module")
def sets():
    cfg = load_config()
    out = []
    for seed in (31, 32, 33):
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


@pytest.fixture()
def saved(sets, tmp_path):
    cfg, ss = sets
    model = IsolationForestModel(cfg.baselines, "c", "v2", seed=7).fit(items_of(ss[:2], "v2"))
    save_model(tmp_path / "iforest_c_v2", model, config=cfg, extra={"branch": "synthetic"})
    return cfg, ss, model, tmp_path / "iforest_c_v2"


def test_metadata_is_complete(saved):
    cfg, ss, model, stem = saved
    meta = read_metadata(stem)
    for key in ("schema_version", "model_id", "kind", "input_variant", "phase_variant", "window_n", "fs", "seed", "n_train", "train_records", "params",
                "input_layout", "config_snapshot", "section_hashes", "python", "numpy", "sklearn", "saved_at", "branch"):
        assert key in meta, key
    assert meta["schema_version"] == SCHEMA_VERSION and meta["model_id"] == "iforest_c_v2" and meta["thresholds"] is None
    assert set(meta["config_snapshot"]) == {*INPUT_SECTIONS, "signal"} and set(meta["section_hashes"]) == set(meta["config_snapshot"])
    assert "phase features" in meta["input_layout"] and meta["config_snapshot"]["cycles"]["pre_s"] == cfg.cycles.pre_s
    assert meta["section_hashes"] == section_hashes(config_snapshot(cfg))


def test_the_rule_baseline_has_no_input_layout_of_a_design_matrix(sets, tmp_path):
    cfg, ss = sets
    save_model(tmp_path / "rule", RuleBaseline(cfg.baselines).fit(items_of(ss[:1])), config=cfg)
    assert "no learned input" in read_metadata(tmp_path / "rule")["input_layout"]


def test_same_configuration_is_compatible(saved):
    cfg, _, _, stem = saved
    assert compatibility_problems(read_metadata(stem), cfg) == []
    assert compatibility_problems(read_metadata(stem), load_config()) == []


@pytest.mark.parametrize("section,key,value", [("cycles", "pre_s", 0.3), ("phase", "narrow_low_hz", 4.0), ("rpeak", "threshold_factor", 0.35),
                                               ("preprocessing", "lowpass_hz", 35.0), ("signal", "sampling_rate_hz", 250.0)])
def test_every_change_of_the_input_is_listed(saved, section, key, value):
    cfg, _, _, stem = saved
    other = load_config(overrides={section: {key: value}})
    problems = compatibility_problems(read_metadata(stem), other)
    assert any(f"{section}.{key}" in p for p in problems), problems
    if section == "signal":
        assert any("sampling rate" in p for p in problems)


def test_a_change_that_does_not_touch_the_input_is_allowed(saved):
    cfg, _, _, stem = saved
    other = load_config(overrides={"training": {"epochs": 7}, "thresholds": {"percentile": 95.0}, "baselines": {"forest_trees": 50}})
    assert compatibility_problems(read_metadata(stem), other) == []


def test_load_model_checked_loads_and_refuses(saved):
    cfg, ss, model, stem = saved
    back = load_model_checked(stem, cfg)
    rows = np.flatnonzero(normal_train_mask(ss[2], "v2"))
    assert np.array_equal(back.score(ss[2], rows), model.score(ss[2], rows))
    with pytest.raises(ModelError, match=r"does not fit the current configuration[\s\S]*cycles\.post_s[\s\S]*cycles\.pre_s"):
        load_model_checked(stem, load_config(overrides={"cycles": {"pre_s": 0.3, "post_s": 0.5}}))


def test_a_model_saved_before_step_5_6_is_refused(saved):
    cfg, _, _, stem = saved
    meta = read_metadata(stem)
    for key in ("config_snapshot", "schema_version"):
        meta.pop(key)
    stem.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ModelError, match="train it again"):
        load_model_checked(stem, cfg)


def test_load_model_checked_reports_missing_files(saved, tmp_path):
    cfg, _, _, stem = saved
    with pytest.raises(ModelError, match="cannot read the metadata"):
        load_model_checked(tmp_path / "nothing", cfg)
    stem.with_suffix(".joblib").unlink()
    with pytest.raises(ModelError, match="no model file"):
        load_model_checked(stem, cfg)


def test_thresholds_are_stored_without_choosing_a_method(saved):
    cfg, _, _, stem = saved
    assert read_thresholds(stem) is None
    write_thresholds(stem, {"fixed": 1.0, "pct": 0.25, "mean+3sd": 0.31, "best-F1": 0.2}, {"branch": "synthetic", "calibration_records": ["r1", "r2"]})
    t = read_thresholds(stem)
    assert t["values"] == {"fixed": 1.0, "pct": 0.25, "mean+3sd": 0.31, "best-F1": 0.2} and t["selected_method"] is None
    assert t["source"]["calibration_records"] == ["r1", "r2"] and "Phase 6" in t["note"]
    assert read_metadata(stem)["kind"] == "iforest"  # the rest of the metadata is kept
    assert compatibility_problems(read_metadata(stem), cfg) == []


def test_write_thresholds_needs_existing_metadata(tmp_path):
    with pytest.raises(ModelError, match="cannot read the metadata"):
        write_thresholds(tmp_path / "nothing", {"fixed": 1.0}, {})


def test_autoencoder_metadata_and_checked_loading(sets, tmp_path):
    torch = pytest.importorskip("torch")  # noqa: F841
    from ecg_phase_ai.config import TrainingConfig
    from ecg_phase_ai.models.autoencoder import ConvAutoencoder, save_autoencoder

    cfg, ss = sets
    model = ConvAutoencoder(cfg.model, TrainingConfig(epochs=2, batch_size=64, patience=3), "c", "v1", seed=2, device="cpu").fit(items_of(ss[:2], "v1"), items_of(ss[2:], "v1"))
    save_autoencoder(tmp_path / "conv_c_v1", model, config=cfg, extra={"branch": "mitbih"})
    meta = read_metadata(tmp_path / "conv_c_v1")
    assert meta["kind"] == "conv_ae" and "torch" in meta and len(meta["history"]) == len(model.result.history) and meta["config_snapshot"]["phase"] == config_snapshot(cfg)["phase"]
    back = load_model_checked(tmp_path / "conv_c_v1", cfg)
    rows = np.flatnonzero(normal_train_mask(ss[2], "v1"))
    assert np.allclose(back.score(ss[2], rows), model.score(ss[2], rows), rtol=1e-5, atol=1e-9)
    with pytest.raises(ModelError, match="does not fit"):
        load_model_checked(tmp_path / "conv_c_v1", load_config(overrides={"phase": {"narrow_low_hz": 4.0}}))
