"""Phase features per cardiac cycle for a whole record or a stream (step 4.5, TD-38).

    Pipeline (filter -> R peaks -> cycles)  --signal-->  CausalPhaseVariant V1 / V2  --> CycleFeatureExtractor V1 / V2

`PhaseFeaturePipeline.process(chunk)` returns the output of the ordinary pipeline and, per variant, the features of the cycles that became
complete. The reference amplitudes of the phase variants come from `compute_phase_reference` (the same reference segment as the quality check).
`extract_record_features` runs a whole record; `save_phase_features` / `load_phase_features` store the result in a separate file
(`<record>_phase.npz` + `<record>_phase.json`): the features never overwrite the raw signal (SRS 7.4).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import AppConfig
from ecg_phase_ai.cycle_analysis import RPeakDetector
from ecg_phase_ai.phase import FEATURE_NAMES, CausalPhaseVariant, CycleFeatureExtractor, CycleFeatures, PhaseError, phase_reference_amplitude
from ecg_phase_ai.preprocessing import CausalFilter, PreprocessingError

from .pipeline import Pipeline, PipelineOutput
from .reference import compute_reference

VARIANTS = ("v1", "v2")
REFERENCE_S = 15.0


def compute_phase_reference(config: AppConfig, fs: float, reference_signal) -> dict[str, float]:
    """Reference amplitude of V1 and V2: median amplitude of the analytic signal at the R peaks of the filtered reference segment."""
    out = CausalFilter(config.preprocessing, fs).process(np.asarray(reference_signal, dtype=np.float64))
    beats = np.array(sorted({b.sample for b in RPeakDetector(config.rpeak, fs).process(out.raw)}), dtype=int)
    try:
        return {v: phase_reference_amplitude(config.phase, fs, out.signal, beats, v) for v in VARIANTS}
    except PhaseError as exc:
        raise PreprocessingError(f"phase reference amplitudes: {exc}") from exc


class PhaseFeaturePipeline:
    """Streaming: `process(chunk)` -> (PipelineOutput, {"v1": [CycleFeatures], "v2": [CycleFeatures]})."""

    def __init__(self, config: AppConfig, fs: float, *, scale: float, qrs_height: float, phase_reference: dict[str, float]) -> None:
        self.fs = float(fs)
        self.pipeline = Pipeline(config, fs, scale=scale, qrs_height=qrs_height)
        self._chains = {v: CausalPhaseVariant(config.phase, fs, phase_reference[v], v) for v in VARIANTS}
        self.extractors = {v: CycleFeatureExtractor(config.phase, fs, phase_reference[v], v) for v in VARIANTS}

    def reset(self) -> None:
        self.pipeline.reset()
        for v in VARIANTS:
            self._chains[v].reset()
            self.extractors[v].reset()

    def process(self, chunk):
        out = self.pipeline.process(chunk)
        features = {v: self.extractors[v].process(self._chains[v].process(out.signal), out.cycles) for v in VARIANTS}
        return out, features


@dataclass
class PhaseFeatureTable:
    """Features of all cycles of a record. Row k is the same cycle in V1 and V2."""

    fs: float
    index: np.ndarray
    r_sample: np.ndarray
    rr_prev: np.ndarray
    rr_next: np.ndarray
    complete_at: np.ndarray
    ready_at: dict[str, np.ndarray]
    covered: dict[str, np.ndarray]
    values: dict[str, np.ndarray]  # (n, N_FEATURES), NaN where not defined
    defined: dict[str, np.ndarray]


def extract_record_features(config: AppConfig, fs: float, signal, *, reference_s: float = REFERENCE_S, chunk: int = 360) -> tuple[PhaseFeatureTable, dict]:
    """Features of a whole record; the reference segment is its first `reference_s` seconds. Returns (table, metadata)."""
    x = np.asarray(signal, dtype=np.float64)
    ref_signal = x[: int(reference_s * fs)]
    ref = compute_reference(config, fs, ref_signal)
    phase_ref = compute_phase_reference(config, fs, ref_signal)
    p = PhaseFeaturePipeline(config, fs, scale=ref.scale, qrs_height=ref.qrs_height, phase_reference=phase_ref)
    rows: dict[str, list[CycleFeatures]] = {v: [] for v in VARIANTS}
    for a in range(0, len(x), chunk):
        _, features = p.process(x[a : a + chunk])
        for v in VARIANTS:
            rows[v].extend(features[v])
    n = min(len(rows[v]) for v in VARIANTS)
    a = rows["v1"][:n]
    table = PhaseFeatureTable(
        fs=float(fs),
        index=np.array([r.index for r in a], dtype=np.int64),
        r_sample=np.array([r.r_sample for r in a], dtype=np.int64),
        rr_prev=np.array([r.rr_prev for r in a], dtype=np.int64),
        rr_next=np.array([r.rr_next for r in a], dtype=np.int64),
        complete_at=np.array([r.complete_at for r in a], dtype=np.int64),
        ready_at={v: np.array([r.ready_at for r in rows[v][:n]], dtype=np.int64) for v in VARIANTS},
        covered={v: np.array([r.covered for r in rows[v][:n]], dtype=bool) for v in VARIANTS},
        values={v: np.array([r.values for r in rows[v][:n]], dtype=np.float64).reshape(n, len(FEATURE_NAMES)) for v in VARIANTS},
        defined={v: np.array([r.defined for r in rows[v][:n]], dtype=bool).reshape(n, len(FEATURE_NAMES)) for v in VARIANTS},
    )
    ph = config.phase
    meta = {
        "fs": float(fs), "n_cycles": int(n), "reference_s": float(reference_s), "feature_names": list(FEATURE_NAMES),
        "reference_scale": ref.scale, "reference_qrs_height": ref.qrs_height, "phase_reference_amplitude": phase_ref,
        "hilbert_length": ph.hilbert_length, "window": ph.window, "mask_min_amplitude": ph.mask_min_amplitude,
        "narrow_band_hz": [ph.narrow_low_hz, ph.narrow_high_hz], "narrow_order": ph.narrow_order,
        "qrs_half_window_s": ph.qrs_half_window_s, "min_frequency_samples": ph.min_frequency_samples,
        "v2_shift_samples": p.extractors["v2"].shift,
    }
    return table, meta


def save_phase_features(directory, record_id: str, table: PhaseFeatureTable, meta: dict) -> Path:
    """Write <record_id>_phase.npz and <record_id>_phase.json into `directory` (created if needed)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    arrays = {"fs": np.float64(table.fs), "index": table.index, "r_sample": table.r_sample, "rr_prev": table.rr_prev, "rr_next": table.rr_next,
              "complete_at": table.complete_at, "feature_names": np.array(FEATURE_NAMES)}
    for v in VARIANTS:
        arrays[f"features_{v}"] = table.values[v]
        arrays[f"defined_{v}"] = table.defined[v]
        arrays[f"covered_{v}"] = table.covered[v]
        arrays[f"ready_at_{v}"] = table.ready_at[v]
    path = d / f"{record_id}_phase.npz"
    np.savez_compressed(path, **arrays)
    (d / f"{record_id}_phase.json").write_text(json.dumps({"record_id": record_id, **meta}, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_phase_features(directory, record_id: str) -> tuple[PhaseFeatureTable, dict]:
    d = Path(directory)
    meta = json.loads((d / f"{record_id}_phase.json").read_text(encoding="utf-8"))
    with np.load(d / f"{record_id}_phase.npz") as z:
        table = PhaseFeatureTable(
            fs=float(z["fs"]), index=z["index"], r_sample=z["r_sample"], rr_prev=z["rr_prev"], rr_next=z["rr_next"], complete_at=z["complete_at"],
            ready_at={v: z[f"ready_at_{v}"] for v in VARIANTS}, covered={v: z[f"covered_{v}"] for v in VARIANTS},
            values={v: z[f"features_{v}"] for v in VARIANTS}, defined={v: z[f"defined_{v}"] for v in VARIANTS},
        )
    return table, meta
