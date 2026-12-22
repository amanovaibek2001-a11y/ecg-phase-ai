"""Diagnosis of Exp. 4: why are the models of K = 5 and 10 worse than K = 1? (Phase 6, step 6.9; TD-55; METHODOLOGY 11.) VALIDATION records only.

    python scripts\\diagnose_sequence_models.py

No model is trained and no test record is read. The saved models of `models\\sequence` are applied to the same cycles as in Exp. 4 (the cycles that have a complete
window of K = 10) and the same errors are turned into a score in three ways: `mean` of the K cycles (the score of Exp. 4), `last` (the error of the last cycle of the
window only), `max` (the worst cycle of the window); and the window is labelled in two ways: by its LAST cycle (the label of Exp. 4) or "pathology if any of the K cycles is
pathological" (windows with an artifact or an unlabelled cycle are left out of this label). Hypotheses fixed before the run (TD-55):
  H1, the loss comes from the scheme (a pathological cycle stays in the next K - 1 windows, whose last cycle is normal, and its error is divided by K);
  H2, the models of windows are worse by themselves.
A variant "recovers" the level of K = 1 if its mean ROC-AUC over the seeds is not lower than that of K = 1 minus 0.01 (the spread of the K = 1 seeds is about 0.004).
If the variants that remove the smearing (the label "any of K", the score `last`) recover, this supports H1; if no variant recovers, it supports H2 or another cause.
Also printed: the mean score of the NORMAL last cycles that have a pathological cycle among the previous K - 1 against the other normal ones, and their share (direct look at H1).
This is a description on 10 validation records, with no intervals and no verdicts of TD-47: it does not change the result of Exp. 4 and does not allow K > 1 into the prototype.
Results: --report (text) and --out (results.json).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_protocol
from ecg_phase_ai.evaluation import EvaluationError, restrict, score_record, spread, variant_scores, window_labels
from ecg_phase_ai.evaluation.metrics import pr_auc, roc_auc
from ecg_phase_ai.features import LABEL_NORMAL, LABEL_PATHOLOGY
from ecg_phase_ai.models import ModelError, load_model_checked
from ecg_phase_ai.models.base import usable_rows
from ecg_phase_ai.models.preliminary import load_sets

SEQ = ("lstm_ae", "cnn_lstm_ae")
INPUTS = ("a", "c_v1")
TOLERANCE = 0.01  # a variant "recovers" the level of K = 1 if its mean ROC-AUC >= the K = 1 mean - TOLERANCE (fixed before the run)
VARIANTS = (("mean", "last"), ("last", "last"), ("max", "last"), ("mean", "any"), ("max", "any"), ("last", "any"))  # (score, label)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def labelled_rows(model, cs):
    return np.flatnonzero(usable_rows(cs, model.input_variant, model.phase_variant) & np.isin(cs.label, (LABEL_NORMAL, LABEL_PATHOLOGY)))


def collect(model, val, keep):
    """Per-cycle errors (n, K), the labels of the window cycles (n, K) and the cycle numbers (n), on the labelled cycles that are in `keep`."""
    errs, wls, ends, recs = [], [], [], []
    for cs in val:
        rows = labelled_rows(model, cs)
        if not len(rows):
            continue
        err, win = model.window_cycle_errors(cs, rows)
        have = np.isfinite(err).all(axis=1)
        if not np.allclose(err[have].mean(axis=1), model.score(cs, rows[have]), rtol=1e-5, atol=1e-9):
            raise EvaluationError(f"record {cs.record_id}: the mean of the cycle errors differs from the score of the model")
        rows, err, win = rows[have], err[have], win[have]
        if keep is not None:
            m = np.isin(cs.index[rows], keep.get(cs.record_id, np.array([], dtype=cs.index.dtype)))
            rows, err, win = rows[m], err[m], win[m]
        if not len(rows):
            continue
        errs.append(err)
        wls.append(cs.label[win])
        ends.append(cs.index[rows])
        recs.append(np.full(len(rows), cs.record_id))
    if not errs:
        raise EvaluationError("no cycle with a complete window")
    return np.concatenate(errs), np.concatenate(wls), np.concatenate(ends), np.concatenate(recs)


def evaluate_model(err, wl):
    s, lab = variant_scores(err), window_labels(wl)
    out = {"n": int(len(err))}
    for score_name, label_name in VARIANTS:
        if label_name == "last":
            y, ok = lab["y_last"], np.ones(len(err), dtype=bool)
        else:
            y, ok = lab["y_any"], lab["ok_any"]
        out[f"{score_name}|{label_name}"] = {"n": int(ok.sum()), "n_pathology": int(y[ok].sum()), "roc_auc": roc_auc(s[score_name][ok], y[ok]), "pr_auc": pr_auc(s[score_name][ok], y[ok])}
    normal = ~lab["y_last"]
    prev = normal & lab["previous_pathology"]
    rest = normal & ~lab["previous_pathology"]
    out["smearing"] = {"n_normal": int(normal.sum()), "n_normal_after_pathology": int(prev.sum()), "share_normal_after_pathology": float(prev.sum() / max(normal.sum(), 1)),
                       "mean_score_after_pathology": float(s["mean"][prev].mean()) if prev.any() else float("nan"),
                       "mean_score_other_normal": float(s["mean"][rest].mean()) if rest.any() else float("nan"),
                       "mean_score_pathology": float(s["mean"][lab["y_last"]].mean()) if lab["y_last"].any() else float("nan")}
    return out


def run(args, config):
    mit = load_protocol(args.protocol)["splits"]
    val = load_sets(args.cycles, [f"mitbih_{r}" for r in mit["val"]])  # test records are never read here
    t0 = time.perf_counter()
    results, keeps = {}, {}
    kmax = max(args.ks)
    for inp in INPUTS:
        first = next((Path(args.sequence) / f"mitbih_{kind}_k{kmax}_{inp}_s{seed}" for kind in SEQ for seed in args.seeds
                      if (Path(args.sequence) / f"mitbih_{kind}_k{kmax}_{inp}_s{seed}").with_suffix(".pt").exists()), None)
        if first is None:
            continue  # no model of the largest K for this input
        _, _, ends, recs_ = collect(load_model_checked(first, config), val, None)  # the cycles that have a complete window of the largest K
        keeps[inp] = {r: ends[recs_ == r] for r in np.unique(recs_)}
        for kind in SEQ:
            for k in sorted(args.ks):
                for seed in args.seeds:
                    stem = Path(args.sequence) / f"mitbih_{kind}_k{k}_{inp}_s{seed}"
                    if not stem.with_suffix(".pt").exists():
                        continue
                    model = load_model_checked(stem, config)
                    if k == 1:  # the reference: the usual score of the K = 1 model on the common cycles
                        recs = restrict([x for x in (score_record(model, cs) for cs in val) if x is not None], keeps[inp])
                        s = np.concatenate([r.scores for r in recs])
                        y = np.concatenate([r.label for r in recs])
                        results[(kind, inp, 1, seed)] = {"n": int(len(s)), "reference": {"roc_auc": roc_auc(s, y), "pr_auc": pr_auc(s, y)}}
                        continue
                    err, wl, _, _ = collect(model, val, keeps[inp])
                    results[(kind, inp, k, seed)] = evaluate_model(err, wl)
        print(f"   [{time.strftime('%H:%M:%S')}] input {inp}: done", file=sys.stderr, flush=True)
    return results, time.perf_counter() - t0


def report(results, args, seconds):
    seeds = args.seeds
    lines = [f"== Diagnosis of Exp. 4 on MIT-BIH validation records (test split not opened); {len(seeds)} seeds; {seconds:.0f} s",
             f"   a variant recovers K = 1 if its mean ROC-AUC >= K=1 mean - {TOLERANCE} (rule fixed before the run); no intervals, no verdicts of TD-47"]
    for inp in INPUTS:
        for kind in SEQ:
            ref = [results[(kind, inp, 1, s)]["reference"] for s in seeds if (kind, inp, 1, s) in results]
            if not ref:
                continue
            r_auc, r_pr = spread([r["roc_auc"] for r in ref])["mean"], spread([r["pr_auc"] for r in ref])["mean"]
            lines.append(f"-- {kind} {inp}: K = 1 reference ROC-AUC {r_auc:.3f}, PR-AUC {r_pr:.3f} (the same cycles)")
            for k in sorted(args.ks):
                if k == 1:
                    continue
                rows = [results[(kind, inp, k, s)] for s in seeds if (kind, inp, k, s) in results]
                if not rows:
                    continue
                lines.append(f"   K = {k}   score|label            ROC-AUC (range)        PR-AUC   cycles  recovers K=1")
                for sc, lb in VARIANTS:
                    a = spread([r[f"{sc}|{lb}"]["roc_auc"] for r in rows])
                    p = spread([r[f"{sc}|{lb}"]["pr_auc"] for r in rows])
                    n = rows[0][f"{sc}|{lb}"]["n"]
                    lines.append(f"            {sc:<5}|{lb:<5}             {a['mean']:.3f} ({a['min']:.3f}-{a['max']:.3f})   {p['mean']:.3f}   {n:>6}  {'yes' if a['mean'] >= r_auc - TOLERANCE else 'no'}")
                sm = {key: spread([r["smearing"][key] for r in rows])["mean"] for key in rows[0]["smearing"]}
                lines.append(f"            normal last cycles with a pathological cycle among the previous K-1: {100 * sm['share_normal_after_pathology']:.1f} % of the normal cycles; "
                             f"mean score {sm['mean_score_after_pathology']:.3f} against {sm['mean_score_other_normal']:.3f} (other normal) and {sm['mean_score_pathology']:.3f} (pathology)")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--sequence", default="models/sequence")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--out", default="experiments/exp4_diagnosis")
    parser.add_argument("--report", default="reports/exp4_diagnosis.txt")
    args = parser.parse_args()
    try:
        config = load_config()
        if 1 not in args.ks or max(args.ks) == 1:
            raise ModelError("--ks must include 1 (the reference) and at least one K > 1")
        results, seconds = run(args, config)
        text = report(results, args, seconds)
        print(text)
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text + "\n", encoding="utf-8")
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        data = {"step": "6.9", "split": "val", "experiment": "Exp. 4 diagnosis", "seeds": args.seeds, "tolerance": TOLERANCE,
                "models": {"|".join(map(str, k)): v for k, v in results.items()}}
        (out / "results.json").write_text(json.dumps(clean(data), indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"written: {args.report}, {out / 'results.json'}")
    except (ConfigError, DatasetError, ModelError, EvaluationError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
