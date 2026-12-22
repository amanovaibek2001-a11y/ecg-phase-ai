"""Sensitivity of the evaluation to the label rule of MIT-BIH (Phase 6, step 6.6, TD-51; R-34).

The main results use the strict rule of TD-28 (S0): a window with any beat other than N is a pathology, so bundle branch blocks (L, R) are pathology and the
records of such patients are almost all "pathology". Two other rules look at the beat of the cycle itself (the annotated beat nearest to its R, stored in the cycle
set as `symbol`; the window around it is not looked at):
  S1  pathology if the own beat is not N (a neighbour beat in the window no longer makes the cycle pathology);
  S2  as S1, but L and R count as normal (a block is the normal rhythm of that patient).
Artifacts and unlabelled cycles stay as they are, and a cycle without an own beat (empty symbol) keeps its strict label. Only the evaluation labels change:
the models, the thresholds and the cycles that calibrate a threshold (`clean`) stay those of the strict rule, so the effect of the label rule alone is seen.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ecg_phase_ai.evaluation.experiments import ScoredRecord
from ecg_phase_ai.evaluation.metrics import EvaluationError
from ecg_phase_ai.features import LABEL_NORMAL, LABEL_PATHOLOGY

NORMAL_SYMBOLS = {"S1": frozenset({"N"}), "S2": frozenset({"N", "L", "R"})}
RULES = ("S0", "S1", "S2")


def own_symbols(sr: ScoredRecord, cs) -> np.ndarray:
    """The symbol of the own beat (the annotated beat nearest to R, stored in the cycle set) of every scored cycle of `sr`; "" if there is none."""
    order = np.argsort(cs.index, kind="stable")
    pos = np.searchsorted(cs.index[order], sr.index)
    if (pos >= len(order)).any() or not np.array_equal(cs.index[order][np.minimum(pos, len(order) - 1)], sr.index):
        raise EvaluationError(f"record {sr.record}: the scored cycles are not in the cycle set")
    return np.array([str(x) for x in np.asarray(cs.symbol)[order[pos]]], dtype="U2")


def relabel(sr: ScoredRecord, cs, rule: str) -> ScoredRecord:
    """The scored record with the labels of `rule`; S0 returns the record as it is. `cs` is the cycle set the record was scored from."""
    if rule == "S0":
        return sr
    if rule not in NORMAL_SYMBOLS:
        raise EvaluationError(f"unknown label rule {rule!r}")
    symbol = own_symbols(sr, cs)
    new = sr.label.copy()
    has_beat = symbol != ""
    own_normal = np.array([x in NORMAL_SYMBOLS[rule] for x in symbol])
    new[has_beat] = np.where(own_normal[has_beat], LABEL_NORMAL, LABEL_PATHOLOGY)
    return replace(sr, label=new)


def prevalence(records: list[ScoredRecord]) -> dict:
    """Pathology share of the pooled cycles and the number of records that are almost all pathology (the 'continuous pathology' records of step 6.2)."""
    n = sum(len(r.label) for r in records)
    p = sum(int(r.label.sum()) for r in records)
    return {"n": n, "n_pathology": p, "share": p / n if n else float("nan"), "records_over_half": [r.record for r in records if len(r.label) and r.label.mean() > 0.5]}
