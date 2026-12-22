"""Detection by the type of the own beat (Phase 6, step 6.6b, TD-52; R-34).

Step 6.6 showed that about 83 % of the "pathology" cycles of the validation records are bundle branch blocks (L, R), so the AUC of the strict rule mostly says how
well a model separates a block from a normal cycle. Here every type of own beat (the annotated beat nearest to the R of the cycle, `symbol` of the cycle set) is
compared with the REFERENCE: strict-normal cycles whose own beat is N (no block, no neighbour anomaly in the window). Per type: the number of cycles and records,
the share flagged at the fixed threshold of step 6.4, and the ROC-AUC of the type against the reference. The group "nonblock" is every type except N, L, R.
Reading rule fixed before the run (TD-52): a type with at least `min_n` cycles is "detected" if its AUC against the reference is at least `auc_at` and its flagged
share is at least `flag_at`; with fewer cycles "too few" (no conclusion). The limits are descriptive, not a test.
"""

from __future__ import annotations

import numpy as np

from ecg_phase_ai.evaluation.experiments import ScoredRecord
from ecg_phase_ai.evaluation.label_rules import own_symbols
from ecg_phase_ai.evaluation.metrics import EvaluationError, bootstrap_by_record, roc_auc

BLOCKS = ("L", "R")
NONBLOCK = "nonblock"
NAMES = {"N": "normal", "L": "left bundle branch block", "R": "right bundle branch block", "V": "premature ventricular", "A": "atrial premature", "a": "aberrated atrial premature",
         "F": "fusion", "j": "junctional escape", "J": "junctional premature", "S": "supraventricular premature", "e": "atrial escape", "E": "ventricular escape",
         "B": "bundle branch block beat", "Q": "unclassifiable", "?": "unclassifiable", "f": "fusion paced", "r": "R on T", "n": "supraventricular escape", NONBLOCK: "all except N, L, R"}


def beat_verdict(n: int, auc: float, flagged: float, min_n: int = 30, auc_at: float = 0.90, flag_at: float = 0.5) -> str:
    """"too few" below `min_n` cycles; otherwise "detected" if AUC >= auc_at and flagged share >= flag_at, else "not detected"."""
    if n < min_n:
        return "too few"
    if np.isfinite(auc) and np.isfinite(flagged) and auc >= auc_at and flagged >= flag_at:
        return "detected"
    return "not detected"


def stack(records: list[ScoredRecord], sets: list, thresholds: dict[str, float]):
    """Pooled arrays over the records: scores, strict labels, own symbols, record ids, flagged (score at or above the threshold of its record)."""
    if len(records) != len(sets):
        raise EvaluationError("records and cycle sets differ in number")
    s = np.concatenate([r.scores for r in records])
    y = np.concatenate([r.label for r in records])
    sym = np.concatenate([own_symbols(r, c) for r, c in zip(records, sets)])
    rid = np.concatenate([np.full(len(r.scores), r.record) for r in records])
    flagged = s >= np.concatenate([np.full(len(r.scores), thresholds[r.record]) for r in records])
    return s, y, sym, rid, flagged


def group_masks(sym: np.ndarray) -> dict[str, np.ndarray]:
    """One mask per own-beat type other than N (and other than "" = no own beat), plus the group of all types except N, L, R."""
    out = {g: sym == g for g in sorted(set(sym.tolist()) - {"", "N"})}
    nb = ~np.isin(sym, ["", "N", *BLOCKS])
    if nb.any():
        out[NONBLOCK] = nb
    return out


def beat_type_rows(records, sets, thresholds, bootstrap_n: int = 0, confidence: float = 0.95, seed: int = 0, min_n: int = 30, auc_at: float = 0.90, flag_at: float = 0.5) -> dict:
    """Per type of own beat: n, records, flagged share, AUC against the reference (with a bootstrap interval over records if `bootstrap_n`), verdict; and the reference."""
    s, y, sym, rid, flagged = stack(records, sets, thresholds)
    ref = (y == 0) & (sym == "N")
    if ref.sum() < 2:
        raise EvaluationError("no reference cycles (strict normal with an own N beat)")
    out = {"reference": {"n": int(ref.sum()), "flagged": float(flagged[ref].mean())}, "types": {}, "per_record": {}}
    for g, m in group_masks(sym).items():
        m = m & np.isin(y, (0, 1))
        n = int(m.sum())
        if n == 0:
            continue
        both = m | ref
        lab = m[both].astype(int)
        auc = roc_auc(s[both], lab) if lab.any() and not lab.all() else float("nan")
        row = {"n": n, "n_records": int(len(set(rid[m].tolist()))), "flagged": float(flagged[m].mean()), "roc_auc": auc, "verdict": beat_verdict(n, auc, float(flagged[m].mean()), min_n, auc_at, flag_at)}
        if bootstrap_n and np.isfinite(auc):
            try:
                b = bootstrap_by_record(s[both], lab, rid[both], roc_auc, n_boot=bootstrap_n, confidence=confidence, seed=seed)
                row["roc_auc_low"], row["roc_auc_high"] = b.low, b.high
            except EvaluationError as exc:
                row["interval_error"] = str(exc)
        out["types"][g] = row
        out["per_record"][g] = {r: {"n": int((m & (rid == r)).sum()), "flagged": float(flagged[m & (rid == r)].mean())} for r in dict.fromkeys(rid[m].tolist())}
    return out
