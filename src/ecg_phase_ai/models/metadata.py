"""Metadata of saved models and the compatibility check at loading (Phase 5, step 5.6, TD-44; SRS 9.3, 27.4).

Every saved model has a JSON next to its weights. It records the input (variant, window, sampling rate, columns of the input), a snapshot of the
configuration sections that define the input (preprocessing, R peaks, phase, cycles, sampling rate) with a hash of each, the seed, the training
parameters and records, the versions of the libraries, and, once `evaluate_thresholds.py --save` has run, the thresholds with their source.
A model is applied only to input that is made the way it was trained: `compatibility_problems` lists every difference and loading refuses.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ecg_phase_ai.config import AppConfig, config_to_dict
from ecg_phase_ai.utils import utc_now_iso

from .base import AnomalyModel, ModelError

SCHEMA_VERSION = 1
INPUT_SECTIONS = ("preprocessing", "rpeak", "phase", "cycles")  # change of any of them changes the input of a model

LAYOUTS = {
    "a": "ECG window (window_n samples, divided by the reference R height) + rr_prev, rr_next (s)",
    "b": "7 phase features (NaN -> 0) + 7 masks + rr_prev, rr_next (s)",
    "c": "ECG window + 7 phase features (NaN -> 0) + 7 masks + rr_prev, rr_next (s)",
}


def config_snapshot(config: AppConfig) -> dict[str, Any]:
    """The configuration that defines the input of a model: the sections of INPUT_SECTIONS and the sampling rate."""
    d = config_to_dict(config)
    snap: dict[str, Any] = {k: d[k] for k in INPUT_SECTIONS}
    snap["signal"] = {"sampling_rate_hz": d["signal"]["sampling_rate_hz"]}
    return json.loads(json.dumps(snap))  # tuples -> lists, so that a snapshot read back from JSON compares equal


def section_hashes(snapshot: dict[str, Any]) -> dict[str, str]:
    return {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode("utf-8")).hexdigest()[:16] for k, v in snapshot.items()}


def common_metadata(model: AnomalyModel, config: AppConfig, stem, extra: dict | None = None) -> dict[str, Any]:
    """Fields shared by all saved models; the library-specific ones are added by the saving function."""
    snap = config_snapshot(config)
    return {**model.metadata(), "schema_version": SCHEMA_VERSION, "model_id": Path(stem).name, "numpy": np.__version__,
            "input_layout": LAYOUTS.get(model.input_variant) if model.uses_input else "RR and R amplitude of the cycle (no learned input)",
            "config_snapshot": snap, "section_hashes": section_hashes(snap), "thresholds": None, "saved_at": utc_now_iso(), **(extra or {})}


def read_metadata(stem) -> dict[str, Any]:
    path = Path(stem).with_suffix(".json")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelError(f"cannot read the metadata {path}: {exc}") from exc


def compatibility_problems(meta: dict[str, Any], config: AppConfig) -> list[str]:
    """Every difference between the configuration a model was trained with and the current one (empty list: compatible)."""
    saved = meta.get("config_snapshot")
    if meta.get("schema_version") != SCHEMA_VERSION or not isinstance(saved, dict):
        return ["the model was saved without a configuration snapshot (before step 5.6): train it again"]
    now = config_snapshot(config)
    problems = []
    for section in (*INPUT_SECTIONS, "signal"):
        a, b = saved.get(section, {}), now[section]
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                problems.append(f"{section}.{key}: the model was trained with {a.get(key)!r}, the current configuration has {b.get(key)!r}")
    fs = meta.get("fs")
    if fs is not None and abs(float(fs) - float(config.signal.sampling_rate_hz)) > 1e-9:
        problems.append(f"sampling rate: the model was trained at {fs} Hz, the current configuration has {config.signal.sampling_rate_hz} Hz")
    return problems


def write_thresholds(stem, values: dict[str, float], source: dict[str, Any]) -> None:
    """Store the computed thresholds in the JSON of the model. No method is selected here: the choice is made in Phase 6."""
    meta = read_metadata(stem)
    meta["thresholds"] = {"values": {k: float(v) for k, v in values.items()}, "source": source, "selected_method": None, "saved_at": utc_now_iso(),
                          "note": "computed on validation records; the choice of the method and the check are Phase 6 (test split, once)"}
    Path(stem).with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def read_thresholds(stem) -> dict[str, Any] | None:
    return read_metadata(stem).get("thresholds")


def write_selected_method(stem, method: str | None, selection: dict[str, Any]) -> None:
    """Record the threshold method chosen in step 6.4 (TD-48) in the JSON of the model; `method` None records that none was chosen.
    The thresholds must already be stored (`write_thresholds`) and, for a method, hold a value for it."""
    meta = read_metadata(stem)
    th = meta.get("thresholds")
    if not th:
        raise ModelError(f"{Path(stem).with_suffix('.json')}: no thresholds stored yet")
    if method is not None and method not in th["values"]:
        raise ModelError(f"{Path(stem).with_suffix('.json')}: no threshold value for the method {method!r}")
    th["selected_method"] = method
    th["selection"] = selection
    Path(stem).with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
