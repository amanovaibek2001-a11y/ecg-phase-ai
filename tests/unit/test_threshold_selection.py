"""Choice of the threshold method (Phase 6, step 6.4)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, EvaluationConfig, load_config
from ecg_phase_ai.evaluation import EvaluationError, ScoredRecord, evaluate_held_out, held_out_thresholds, method_threshold, select_method
from ecg_phase_ai.models import ModelError, read_thresholds, write_selected_method, write_thresholds

CONFIG = load_config()
TH = CONFIG.thresholds


def _record(name, normal, pathology=()):
    n = len(normal) + len(pathology)
    scores = np.concatenate([normal, pathology]).astype(float)
    label = np.concatenate([np.zeros(len(normal)), np.ones(len(pathology))]).astype(int)
    r = np.arange(n, dtype=float)
    return ScoredRecord(name, np.arange(n), scores, label, label == 0, r, np.ones(n), r + 0.6)


def _records(k=4, n_normal=50, n_path=5):
    return [_record(f"r{i}", np.linspace(0.1, 0.2, n_normal) + 0.001 * i, np.full(n_path, 5.0)) for i in range(k)]


def test_each_record_gets_the_threshold_of_the_others():
    recs = _records()
    th = held_out_thresholds(recs, "pct", TH)
    for i, r in enumerate(recs):
        others = np.concatenate([x.scores[x.clean] for j, x in enumerate(recs) if j != i])
        assert th[r.record] == pytest.approx(np.percentile(others, TH.percentile))
    assert len(set(th.values())) > 1  # the thresholds differ between records: nothing was calculated on the record itself


def test_fixed_does_not_depend_on_the_records_and_best_f1_uses_labels():
    recs = _records()
    assert set(held_out_thresholds(recs, "fixed", TH).values()) == {TH.fixed_value}
    t = method_threshold("best-F1", recs, TH)
    assert 0.2 < t <= 5.0  # between the normal and the pathology scores


def test_pooled_held_out_metrics_by_hand():
    recs = _records()
    res = evaluate_held_out(recs, "pct", CONFIG)
    th = res["thresholds"]
    flagged_normal = sum(int((r.scores[r.clean] >= th[r.record]).sum()) for r in recs)
    assert res["fpr"] == pytest.approx(flagged_normal / (50 * 4))
    assert res["recall"] == 1.0 and res["n"] == 220 and res["n_pathology"] == 20
    assert res["threshold_min"] <= res["threshold_mean"] <= res["threshold_max"]
    assert "sensitivity" in res["events"] and res["events"]["n_records"] >= 1


def test_errors():
    with pytest.raises(EvaluationError):
        held_out_thresholds(_records(k=1), "pct", TH)
    with pytest.raises(EvaluationError):
        method_threshold("nonsense", _records(), TH)
    no_clean = [_record("a", [], [5.0, 5.0, 5.0]), _record("b", np.linspace(0.1, 0.2, 20))]
    with pytest.raises(EvaluationError, match="without record b"):
        held_out_thresholds(no_clean, "pct", TH)  # the others of b have no clean normal cycle


def _t(**kw):
    return {m: [{"fpr": v[0], "f1": v[1], "recall": 0.5}] * 3 for m, v in kw.items()}


def test_selection_picks_the_best_admitted_label_free_method():
    r = select_method(_t(pct=(0.01, 0.80), **{"mean+3sd": (0.02, 0.85)}, fixed=(0.01, 0.70)), 0.03, 0.01)
    assert r["selected"] == "mean+3sd" and r["methods"]["pct"]["admitted"]


def test_selection_ties_go_to_the_order_of_preference():
    r = select_method(_t(pct=(0.01, 0.900), **{"mean+3sd": (0.02, 0.905)}, fixed=(0.01, 0.895)), 0.03, 0.01)
    assert r["selected"] == "pct" and "preferred by the order" in r["reason"]


def test_selection_excludes_methods_over_the_cap_and_labelled_methods():
    table = _t(pct=(0.01, 0.80), **{"mean+3sd": (0.02, 0.70)}, fixed=(0.5, 0.99))
    table["best-F1"] = [{"fpr": 0.01, "f1": 0.99, "recall": 0.9}]
    r = select_method(table, 0.03, 0.01)
    assert r["selected"] == "pct"  # fixed has the best F1 but flags half of the normal cycles; best-F1 is only a reference
    assert not r["methods"]["fixed"]["admitted"] and not r["methods"]["best-F1"]["label_free"] and not r["methods"]["best-F1"]["admitted"]


def test_selection_can_choose_nothing():
    r = select_method(_t(pct=(0.2, 0.9), **{"mean+3sd": (0.1, 0.8)}, fixed=(0.5, 0.7)), 0.03, 0.01)
    assert r["selected"] is None and "no method" in r["reason"]
    r2 = select_method({"pct": [{"fpr": float("nan"), "f1": 0.9, "recall": 0.5}]}, 0.03, 0.01)
    assert r2["selected"] is None


def test_the_selected_method_is_stored_in_the_model_json(tmp_path):
    stem = tmp_path / "m"
    stem.with_suffix(".json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    with pytest.raises(ModelError, match="no thresholds"):
        write_selected_method(stem, "pct", {})
    write_thresholds(stem, {"fixed": 1.0, "pct": 0.5}, {"branch": "mitbih"})
    write_selected_method(stem, "pct", {"rule": "TD-48"})
    th = read_thresholds(stem)
    assert th["selected_method"] == "pct" and th["selection"] == {"rule": "TD-48"} and th["values"]["pct"] == 0.5
    with pytest.raises(ModelError, match="no threshold value"):
        write_selected_method(stem, "best-F1", {})
    write_selected_method(stem, None, {"reason": "none"})
    assert read_thresholds(stem)["selected_method"] is None


def test_selection_settings_are_validated():
    assert load_config().evaluation.selection_fpr_cap == 0.03 and load_config().evaluation.selection_f1_tie == 0.01
    for bad in ({"selection_fpr_cap": 0.0}, {"selection_fpr_cap": 1.5}, {"selection_f1_tie": -0.1}):
        with pytest.raises(ConfigError):
            load_config(overrides={"evaluation": bad})
    assert EvaluationConfig().selection_fpr_cap == 0.03
