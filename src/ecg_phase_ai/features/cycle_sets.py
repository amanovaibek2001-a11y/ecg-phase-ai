"""Cycle sets: what the models are trained on (Phase 5, step 5.1, TD-39).

For every cardiac cycle (row k of the phase feature table of Phase 4) a set holds

    segment        the filtered ECG R - pre_s ... R + post_s, divided by the reference R height (252 samples at 360 Hz, R at index 90)
    rr_prev/next   the RR intervals before and after the beat (samples)
    phase features 7 numbers per variant (V1, V2) and the masks `defined` of Phase 4 (NaN where not defined)
    label          0 normal, 1 pathology, 2 artifact, 3 not labelled; the same rule for the whole window (TD-28)
    ready_*        sample number from which the input of the variant A / B / C is known (causal)

The window is cut from the output of the same causal filter as in Phase 4, so it never contains a sample later than R + post_s. Rows
whose window leaves the record or whose phase features are not covered stay in the set (the order of the cycles is kept) and are
marked `window_ok` / `covered_*`; `normal_train_mask` selects the clean normal cycles the autoencoders are trained on.

The scaling of the features and of RR (z-score of the training data) is not done here: it is fitted on TRAIN in the training step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import AppConfig
from ecg_phase_ai.datasets import LoadedRecord, MitbihRecord
from ecg_phase_ai.generator.labels import KIND_CODES
from ecg_phase_ai.phase import FEATURE_NAMES
from ecg_phase_ai.pipeline import VARIANTS, PhaseFeatureTable
from ecg_phase_ai.preprocessing import CausalFilter

LABEL_NORMAL, LABEL_PATHOLOGY, LABEL_ARTIFACT, LABEL_NONE = 0, 1, 2, 3
LABEL_NAMES = ("normal", "pathology", "artifact", "none")
MATCH_S = 0.15  # a cycle gets the symbol of the annotated beat nearest to its R within this time (information only)
INPUT_VARIANTS = ("a", "b", "c")  # A raw ECG, B phase features, C both (METHODOLOGY 8)


class CycleSetError(RuntimeError):
    """A cycle set is inconsistent with the configuration or the phase features."""


@dataclass
class CycleSet:
    record_id: str
    source: str  # "synthetic" | "mitbih"
    fs: float
    pre_n: int
    post_n: int
    qrs_height: float
    index: np.ndarray
    r_sample: np.ndarray
    rr_prev: np.ndarray
    rr_next: np.ndarray
    complete_at: np.ndarray
    window_ok: np.ndarray
    segments: np.ndarray  # (n, pre_n + post_n) float32; zeros where not window_ok
    label: np.ndarray  # int8
    anomaly_type: np.ndarray  # int16, synthetic only (0 otherwise)
    severity: np.ndarray  # int8, synthetic only
    symbol: np.ndarray  # str, MIT-BIH only ("" otherwise)
    covered: dict[str, np.ndarray]
    values: dict[str, np.ndarray]
    defined: dict[str, np.ndarray]
    ready: dict[str, np.ndarray]  # keys: a, b_v1, b_v2, c_v1, c_v2

    def __len__(self) -> int:
        return len(self.index)

    @property
    def window_n(self) -> int:
        return self.pre_n + self.post_n


# ------------------------------------------------------------------ labels of the windows
def synthetic_window_labels(record: LoadedRecord, starts, stops, r_samples):
    """(label, anomaly_type, severity) of the windows [start, stop) of a synthetic record: artifact > pathology > normal."""
    kind = np.asarray(record.labels.kind)
    csum = {c: np.concatenate([[0], np.cumsum(kind == c)]) for c in (KIND_CODES["pathology"], KIND_CODES["artifact"])}
    starts, stops = np.asarray(starts), np.asarray(stops)
    ok = (starts >= 0) & (stops <= len(kind))
    s, e = np.clip(starts, 0, len(kind)), np.clip(stops, 0, len(kind))
    n_path = csum[KIND_CODES["pathology"]][e] - csum[KIND_CODES["pathology"]][s]
    n_art = csum[KIND_CODES["artifact"]][e] - csum[KIND_CODES["artifact"]][s]
    label = np.where(n_art > 0, LABEL_ARTIFACT, np.where(n_path > 0, LABEL_PATHOLOGY, LABEL_NORMAL)).astype(np.int8)
    label[~ok] = LABEL_NONE
    atype = np.zeros(len(label), dtype=np.int16)
    sev = np.zeros(len(label), dtype=np.int8)
    types, sevs = np.asarray(record.labels.anomaly_type), np.asarray(record.labels.severity)
    for i in np.flatnonzero(ok & (label != LABEL_NORMAL)):
        idx = np.flatnonzero(kind[s[i]:e[i]] != 0) + s[i]
        near = idx[np.argmin(np.abs(idx - r_samples[i]))]  # the labelled sample nearest to R
        atype[i], sev[i] = types[near], sevs[near]
    return label, atype, sev


def mitbih_window_labels(record: MitbihRecord, starts, stops):
    """Labels of the windows by the strict rule of TD-28 (the same as `datasets.window_label`, vectorised)."""
    starts, stops = np.asarray(starts), np.asarray(stops)
    order = np.argsort(record.beat_samples)
    beats, symbols = record.beat_samples[order], record.beat_symbols[order]
    noise = np.sort(record.noise_samples)
    n_noise = np.searchsorted(noise, stops, "left") - np.searchsorted(noise, starts, "left")
    lo, hi = np.searchsorted(beats, starts, "left"), np.searchsorted(beats, stops, "left")
    not_n = np.concatenate([[0], np.cumsum(symbols != "N")])
    n_beats, n_abn = hi - lo, not_n[hi] - not_n[lo]
    label = np.where(n_noise > 0, LABEL_ARTIFACT, np.where(n_beats == 0, LABEL_NONE, np.where(n_abn == 0, LABEL_NORMAL, LABEL_PATHOLOGY)))
    label = label.astype(np.int8)
    label[(starts < 0) | (stops > record.n_samples)] = LABEL_NONE
    return label


def beat_symbols_near(record: MitbihRecord, r_samples, fs: float) -> np.ndarray:
    """Symbol of the annotated beat nearest to each R within `MATCH_S`; "" if there is none."""
    order = np.argsort(record.beat_samples)
    s, sym = record.beat_samples[order], record.beat_symbols[order]
    r = np.asarray(r_samples)
    k = np.clip(np.searchsorted(s, r), 1, len(s) - 1)
    nearest = np.where(np.abs(s[k - 1] - r) <= np.abs(s[k] - r), k - 1, k)
    ok = np.abs(s[nearest] - r) <= int(round(MATCH_S * fs))
    return np.where(ok, sym[nearest], "").astype("U2")


# ------------------------------------------------------------------ building
def check_features_match(config: AppConfig, meta: dict) -> None:
    """The stored phase features must come from the current phase configuration (a stale file is an error, not a silent mix)."""
    ph = config.phase
    expected = {"hilbert_length": ph.hilbert_length, "window": ph.window, "mask_min_amplitude": ph.mask_min_amplitude,
                "narrow_band_hz": [ph.narrow_low_hz, ph.narrow_high_hz], "narrow_order": ph.narrow_order,
                "qrs_half_window_s": ph.qrs_half_window_s, "min_frequency_samples": ph.min_frequency_samples}
    bad = [k for k, v in expected.items() if meta.get(k) != v]
    if bad:
        raise CycleSetError("the stored phase features were made with other parameters (" + ", ".join(
            f"{k}: file {meta.get(k)!r}, config {expected[k]!r}" for k in bad) + "): run build_phase_features.py again")


def build_cycle_set(config: AppConfig, record_id: str, source: str, fs: float, signal, table: PhaseFeatureTable, meta: dict, *,
                    labeler) -> CycleSet:
    """Cycle set of a record. `table`, `meta`: phase features of Phase 4 for the same signal; `labeler(starts, stops, r) -> (label, atype, sev, symbol)`."""
    check_features_match(config, meta)
    if abs(float(meta["fs"]) - float(fs)) > 1e-9:
        raise CycleSetError(f"sampling rate {fs} differs from the phase features ({meta['fs']})")
    x = np.asarray(signal, dtype=np.float64)
    pre_n, post_n = int(round(config.cycles.pre_s * fs)), int(round(config.cycles.post_s * fs))
    filtered = CausalFilter(config.preprocessing, fs).process(x).signal
    height = float(meta["reference_qrs_height"])
    r = table.r_sample
    starts, stops = r - pre_n, r + post_n
    ok = (starts >= 0) & (stops <= len(filtered))
    seg = np.zeros((len(r), pre_n + post_n), dtype=np.float32)
    for i in np.flatnonzero(ok):
        seg[i] = filtered[starts[i]:stops[i]] / height
    label, atype, sev, symbol = labeler(starts, stops, r)
    ready_a = np.maximum(table.complete_at, stops - 1)  # the window and the next R (for rr_next) are known
    ready = {"a": ready_a}
    for v in VARIANTS:
        ready[f"b_{v}"] = table.ready_at[v].copy()
        ready[f"c_{v}"] = np.maximum(ready_a, table.ready_at[v])
    return CycleSet(
        record_id=record_id, source=source, fs=float(fs), pre_n=pre_n, post_n=post_n, qrs_height=height, index=table.index.copy(),
        r_sample=r.copy(), rr_prev=table.rr_prev.copy(), rr_next=table.rr_next.copy(), complete_at=table.complete_at.copy(), window_ok=ok,
        segments=seg, label=label, anomaly_type=atype, severity=sev, symbol=symbol,
        covered={v: table.covered[v].copy() for v in VARIANTS}, values={v: table.values[v].copy() for v in VARIANTS},
        defined={v: table.defined[v].copy() for v in VARIANTS}, ready=ready)


def synthetic_labeler(record: LoadedRecord):
    def labeler(starts, stops, r):
        label, atype, sev = synthetic_window_labels(record, starts, stops, r)
        return label, atype, sev, np.full(len(label), "", dtype="U2")
    return labeler


def mitbih_labeler(record: MitbihRecord, fs: float):
    def labeler(starts, stops, r):
        label = mitbih_window_labels(record, starts, stops)
        return label, np.zeros(len(label), dtype=np.int16), np.zeros(len(label), dtype=np.int8), beat_symbols_near(record, r, fs)
    return labeler


# ------------------------------------------------------------------ selecting rows
def normal_train_mask(cs: CycleSet, phase_variant: str | None = None) -> np.ndarray:
    """Clean normal cycles: the whole window is normal (no pathology, no artifact), the window lies in the record and, if a phase
    variant is given, its features are covered (the settled output of the phase chain)."""
    m = cs.window_ok & (cs.label == LABEL_NORMAL)
    if phase_variant is not None:
        m &= cs.covered[phase_variant]
    return m


def context_indices(cs: CycleSet, k: int, mask: np.ndarray) -> np.ndarray:
    """Row numbers of every run of `k` consecutive cycles (index step 1) in which all rows satisfy `mask`; shape (m, k)."""
    if k < 1:
        raise ValueError("k must be at least 1")
    mask = np.asarray(mask, dtype=bool)
    n = len(cs)
    if n < k:
        return np.zeros((0, k), dtype=np.int64)
    linked = np.concatenate([[False], np.diff(cs.index) == 1])  # row i follows row i - 1
    bad = np.concatenate([[0], np.cumsum(~mask)])
    broken = np.concatenate([[0], np.cumsum(~linked)])
    ends = np.arange(k - 1, n)
    first = ends - k + 1
    good = (bad[ends + 1] - bad[first] == 0) & ((broken[ends + 1] - broken[first + 1]) == 0)
    return (first[good][:, None] + np.arange(k)[None, :]).astype(np.int64)


@dataclass
class ModelInput:
    """Arrays of one input variant for the given rows (shape (n, ...) or (n, k, ...) for contexts); None where the variant has no such part."""

    signal: np.ndarray | None  # (.., window) float32
    features: np.ndarray | None  # (.., 7) float32, NaN replaced by 0
    mask: np.ndarray | None  # (.., 7) float32, 1 where defined
    rr: np.ndarray  # (.., 2) float32, seconds: rr_prev, rr_next


def assemble_input(cs: CycleSet, rows, variant: str, phase_variant: str = "v1") -> ModelInput:
    """Input of variant A (raw ECG + RR), B (phase features + masks + RR) or C (both)."""
    if variant not in INPUT_VARIANTS:
        raise ValueError(f"input variant must be one of {INPUT_VARIANTS}, got {variant!r}")
    if phase_variant not in VARIANTS:
        raise ValueError(f"phase variant must be one of {VARIANTS}, got {phase_variant!r}")
    rows = np.asarray(rows)
    rr = (np.stack([cs.rr_prev[rows], cs.rr_next[rows]], axis=-1) / cs.fs).astype(np.float32)
    signal = cs.segments[rows] if variant in ("a", "c") else None
    if variant in ("b", "c"):
        d = cs.defined[phase_variant][rows]
        features = np.where(d, np.nan_to_num(cs.values[phase_variant][rows], nan=0.0), 0.0).astype(np.float32)
        mask = d.astype(np.float32)
    else:
        features = mask = None
    return ModelInput(signal=signal, features=features, mask=mask, rr=rr)


def ready_at(cs: CycleSet, variant: str, phase_variant: str = "v1") -> np.ndarray:
    """Sample number from which the input of the variant is known."""
    return cs.ready["a"] if variant == "a" else cs.ready[f"{variant}_{phase_variant}"]


# ------------------------------------------------------------------ storage
def save_cycle_set(directory, cs: CycleSet, config: AppConfig) -> Path:
    """`<record>_cycles.npz` + `<record>_cycles.json` in `directory` (created if needed)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    arrays = {k: getattr(cs, k) for k in ("index", "r_sample", "rr_prev", "rr_next", "complete_at", "window_ok", "segments", "label",
                                          "anomaly_type", "severity", "symbol")}
    for v in VARIANTS:
        arrays[f"covered_{v}"], arrays[f"features_{v}"], arrays[f"defined_{v}"] = cs.covered[v], cs.values[v], cs.defined[v]
    for k, a in cs.ready.items():
        arrays[f"ready_{k}"] = a
    path = d / f"{cs.record_id}_cycles.npz"
    np.savez_compressed(path, **arrays)
    meta = {"record_id": cs.record_id, "source": cs.source, "fs": cs.fs, "pre_n": cs.pre_n, "post_n": cs.post_n, "qrs_height": cs.qrs_height,
            "n_cycles": len(cs), "pre_s": config.cycles.pre_s, "post_s": config.cycles.post_s, "feature_names": list(FEATURE_NAMES),
            "label_names": list(LABEL_NAMES), "normalization": "filtered ECG / reference R height (first reference seconds of the record)"}
    (d / f"{cs.record_id}_cycles.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_cycle_set(directory, record_id: str) -> CycleSet:
    d = Path(directory)
    meta = json.loads((d / f"{record_id}_cycles.json").read_text(encoding="utf-8"))
    with np.load(d / f"{record_id}_cycles.npz") as z:
        return CycleSet(
            record_id=meta["record_id"], source=meta["source"], fs=float(meta["fs"]), pre_n=int(meta["pre_n"]), post_n=int(meta["post_n"]),
            qrs_height=float(meta["qrs_height"]), index=z["index"], r_sample=z["r_sample"], rr_prev=z["rr_prev"], rr_next=z["rr_next"],
            complete_at=z["complete_at"], window_ok=z["window_ok"], segments=z["segments"], label=z["label"], anomaly_type=z["anomaly_type"],
            severity=z["severity"], symbol=z["symbol"], covered={v: z[f"covered_{v}"] for v in VARIANTS},
            values={v: z[f"features_{v}"] for v in VARIANTS}, defined={v: z[f"defined_{v}"] for v in VARIANTS},
            ready={k[len("ready_"):]: z[k] for k in z.files if k.startswith("ready_")})
