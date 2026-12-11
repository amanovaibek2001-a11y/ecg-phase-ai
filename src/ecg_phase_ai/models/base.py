"""Interface of the anomaly models and the design matrix of the cycle sets (Phase 5, step 5.2, TD-40).

A model is fitted on rows of cycle sets (`items`: a list of `(CycleSet, rows)`) and gives every row an anomaly score: the larger, the
more unusual the cycle. The score is a number of the model, not a probability of a disease (SRS 9.6). A model remembers the input variant
(A raw ECG, B phase features, C both) and the phase variant (V1 or V2) it was trained with and refuses a set of another window length
or sampling rate.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np

from ecg_phase_ai.features import INPUT_VARIANTS, CycleSet, assemble_input

Items = Sequence[tuple[CycleSet, np.ndarray]]


class ModelError(RuntimeError):
    """A model cannot be fitted, loaded or applied (wrong input, incompatible file, library version)."""


def design_matrix(cs: CycleSet, rows, input_variant: str, phase_variant: str = "v1") -> np.ndarray:
    """Flat float64 matrix (n, d) of the rows: A = [signal, rr]; B = [features, mask, rr]; C = [signal, features, mask, rr]."""
    x = assemble_input(cs, np.asarray(rows), input_variant, phase_variant)
    parts = [p for p in (x.signal, x.features, x.mask, x.rr) if p is not None]
    return np.concatenate([p.reshape(len(x.rr), -1) for p in parts], axis=1).astype(np.float64)


def signal_columns(input_variant: str, window_n: int) -> slice | None:
    """Columns of the ECG window inside the design matrix (None for the input B)."""
    return slice(0, window_n) if input_variant in ("a", "c") else None


def usable_rows(cs: CycleSet, input_variant: str, phase_variant: str = "v1") -> np.ndarray:
    """Rows a model of this input can be applied to: the window is inside the record and, for B and C, the phase features are covered."""
    m = cs.window_ok.copy()
    if input_variant in ("b", "c"):
        m &= cs.covered[phase_variant]
    return m


def stack(items: Items, input_variant: str, phase_variant: str = "v1") -> np.ndarray:
    return np.concatenate([design_matrix(cs, rows, input_variant, phase_variant) for cs, rows in items if len(rows)], axis=0)


class Standardizer:
    """z-score fitted on the normal training rows. The ECG window keeps its shape: one scale for all its columns, a mean per column."""

    def __init__(self, signal_cols: slice | None) -> None:
        self.signal_cols = signal_cols
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> Standardizer:
        self.mean = x.mean(axis=0)
        scale = x.std(axis=0)
        if self.signal_cols is not None:
            s = self.signal_cols
            scale[s] = np.std(x[:, s] - self.mean[s])
        scale[~(scale > 1e-8)] = 1.0  # a constant column (for example a mask that is always 1) stays as it is
        self.scale = scale
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None:
            raise ModelError("the standardizer is not fitted")
        return (x - self.mean) / self.scale


class AnomalyModel(ABC):
    """Common part: input variant, checks of the input, bookkeeping of the training data."""

    kind = "model"
    uses_input = True  # False for the rule baseline (it reads RR and the R amplitude, not a design matrix)

    def __init__(self, input_variant: str = "a", phase_variant: str = "v1", *, seed: int = 42) -> None:
        if input_variant not in INPUT_VARIANTS:
            raise ModelError(f"input variant must be one of {INPUT_VARIANTS}, got {input_variant!r}")
        if phase_variant not in ("v1", "v2"):
            raise ModelError(f"phase variant must be 'v1' or 'v2', got {phase_variant!r}")
        self.input_variant = input_variant
        self.phase_variant = phase_variant
        self.seed = int(seed)
        self.window_n: int | None = None
        self.fs: float | None = None
        self.n_train = 0
        self.train_records: list[str] = []

    # -- to implement
    @abstractmethod
    def _fit(self, items: Items) -> None: ...

    @abstractmethod
    def _score(self, cs: CycleSet, rows: np.ndarray) -> np.ndarray: ...

    def params(self) -> dict[str, Any]:
        return {}

    # -- public
    def fit(self, items: Items) -> AnomalyModel:
        items = [(cs, np.asarray(rows)) for cs, rows in items if len(rows)]
        if not items:
            raise ModelError("no training rows")
        first = items[0][0]
        for cs, rows in items:
            self._check_set(cs, first)
            bad = ~usable_rows(cs, self.input_variant, self.phase_variant)[rows]
            if bad.any():
                raise ModelError(f"record {cs.record_id}: {int(bad.sum())} training rows have no window or no phase features")
        self.window_n, self.fs = first.window_n, first.fs
        self.n_train = int(sum(len(r) for _, r in items))
        self.train_records = [cs.record_id for cs, _ in items]
        self._fit(items)
        return self

    def score(self, cs: CycleSet, rows) -> np.ndarray:
        if self.window_n is None:
            raise ModelError("the model is not fitted")
        rows = np.asarray(rows)
        self._check_set(cs, None)
        bad = ~usable_rows(cs, self.input_variant, self.phase_variant)[rows]
        if bad.any():
            raise ModelError(f"record {cs.record_id}: {int(bad.sum())} rows have no window or no phase features")
        out = self._score(cs, rows)
        if not np.isfinite(out).all():
            raise ModelError("the model produced a score that is not a finite number")
        return out

    def _check_set(self, cs: CycleSet, first: CycleSet | None) -> None:
        ref_n, ref_fs = (first.window_n, first.fs) if first is not None else (self.window_n, self.fs)
        if cs.window_n != ref_n or abs(cs.fs - ref_fs) > 1e-9:
            raise ModelError(f"record {cs.record_id}: window {cs.window_n} samples at {cs.fs} Hz, expected {ref_n} samples at {ref_fs} Hz")

    def metadata(self) -> dict[str, Any]:
        return {"kind": self.kind, "input_variant": self.input_variant, "phase_variant": self.phase_variant if self.input_variant != "a" else None,
                "window_n": self.window_n, "fs": self.fs, "seed": self.seed, "n_train": self.n_train, "n_train_records": len(set(self.train_records)),
                "train_records": sorted(set(self.train_records)), "params": self.params(), "python": sys.version.split()[0]}
