"""Exp. 2: transfer of a model trained on synthetic ECG to MIT-BIH, with a calibration of 5-10 cycles (Phase 6, step 6.5; TD-49; METHODOLOGY 13).

    python scripts\\evaluate_transfer.py --synthetic data\\generated\\quality_eval

Needs the models of train_autoencoder.py with --seeds (branches synthetic and mitbih; Dense and Conv, inputs A and C V1) and of train_baselines.py. Looks at
the MIT-BIH VALIDATION records only (the test split is not opened, R-04); the synthetic val records only give the threshold of the plain variant T0.
Variants (all on the same evaluated cycles: the calibration cycles are removed from every variant):
  T0  model trained on synthetic as it is, threshold mean+3sd of the synthetic val (what a system would use without calibration);
  T1  the same model, threshold mean+3sd of the first N clean normal cycles of the record (label-free calibration);
  T2  T1 and the mean of the model's input standardizer replaced by the mean of those N cycles (recentring), scores computed again;
  R1  reference: the model trained on MIT-BIH train, threshold as in T1 (what the same calibration gives without the domain gap).
Step 6.5b: --n-cal 30 60 120 --n-center 10 (--no-compare --no-reference) asks how long the calibration must be for the threshold (TD-50).
The comparisons T2-T1, T1-R1, T2-R1 use the paired bootstrap over records, one per seed, and the rule of TD-47/TD-49 ("gain shown", "loss shown", otherwise
"not shown", which is not "no difference"). A variant is "admitted" if the median over models and seeds of the share of normal cycles flagged is at most
`selection_fpr_cap` (as in TD-48). Results go to --out (results.json, summary.csv, comparisons.csv); progress to stderr. Nothing here tunes anything.
"""

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_protocol, load_splits
from ecg_phase_ai.evaluation import (
    EvaluationError,
    calibrated_pair,
    calibration_threshold,
    compare_pair,
    method_threshold,
    operating_point,
    pr_auc,
    roc_auc,
    score_record,
    seed_verdict,
)
from ecg_phase_ai.models import ModelError, load_model_checked
from ecg_phase_ai.models.preliminary import load_sets

NN = ("dense_ae", "conv_ae")
REFERENCE = ("pca", "iforest")
INPUTS = ("a", "c_v1")
VARIANTS = ("T0", "T1", "T2", "R1")
COMPARISONS = (("T2", "T1"), ("T1", "R1"), ("T2", "R1"))


def stem_of(branch, family, inp, seed, args):
    base = Path(args.autoencoders) if family in NN else Path(args.baselines)
    stem = base / (f"{branch}_{family}_{inp}" + (f"_s{seed}" if family in NN else ""))
    return stem if stem.with_suffix(".pt" if family in NN else ".joblib").exists() else None


def log(text):
    print(f"   [{time.strftime('%H:%M:%S')}] {text}", file=sys.stderr, flush=True)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def med(values):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return float(np.median(v)) if len(v) else float("nan")


def point(evals, th, method, config):
    """AUC values and the operating point of the evaluated records with the thresholds `th` (a dict per record)."""
    s = np.concatenate([r.scores for r in evals])
    y = np.concatenate([r.label for r in evals])
    row = {"roc_auc": roc_auc(s, y), "pr_auc": pr_auc(s, y)}
    op = operating_point(evals, th, method, config)
    row.update({k: op[k] for k in ("n", "n_pathology", "recall", "fpr", "precision", "f1", "threshold_mean", "threshold_sd")})
    row["events"] = op["events"]
    return row


def run_model(src, ind, cs_list, t0, n_cal, n_center, config):
    """Variants of one source model (and its in-domain reference) for one calibration size: evaluated records, thresholds, skipped records."""
    ev = {v: [] for v in VARIANTS}
    th = {v: {} for v in VARIANTS}
    skipped = []
    for cs in cs_list:
        ps, pi = calibrated_pair(src, cs, n_cal, n_center), calibrated_pair(ind, cs, n_cal, n_center)
        if ps is None or pi is None:
            skipped.append(cs.record_id)
            continue
        rid = cs.record_id
        (cal1, e1), (cal2, e2), (cal3, e3) = ps["plain"], ps["recentred"], pi["plain"]
        ev["T0"].append(e1)
        ev["T1"].append(e1)
        ev["T2"].append(e2)
        ev["R1"].append(e3)
        th["T0"][rid] = t0
        th["T1"][rid] = calibration_threshold(cal1, config.thresholds)
        th["T2"][rid] = calibration_threshold(cal2, config.thresholds)
        th["R1"][rid] = calibration_threshold(cal3, config.thresholds)
    return ev, th, skipped


def run(args, config, mit_val, syn_val):
    results = {}
    for family in (*NN, *(() if args.no_reference else REFERENCE)):
        for inp in INPUTS:
            for n_cal in args.n_cal:
                results[(family, inp, n_cal)] = {"seeds": {}, "skipped": set(), "comparisons": {}}
            for seed in (args.seeds if family in NN else [None]):
                s_stem, i_stem = stem_of("synthetic", family, inp, seed, args), stem_of("mitbih", family, inp, seed, args)
                if s_stem is None or i_stem is None:
                    continue
                log(f"{family} {inp} seed {seed} ...")
                src, ind = load_model_checked(s_stem, config), load_model_checked(i_stem, config)
                syn_recs = [r for r in (score_record(src, cs) for cs in syn_val) if r is not None]
                t0 = method_threshold("mean+3sd", syn_recs, config.thresholds)
                for n_cal in args.n_cal:
                    ev, th, skipped = run_model(src, ind, mit_val, t0, n_cal, args.n_center, config)
                    cell = results[(family, inp, n_cal)]
                    cell["skipped"].update(skipped)
                    if not ev["T1"]:
                        continue
                    cell["seeds"][seed] = {"variants": {v: point(ev[v], th[v], v, config) for v in VARIANTS}, "t0": t0}
                    if family in NN and not args.no_compare:
                        rows = {}
                        for i, (x, y) in enumerate(COMPARISONS):
                            try:
                                rows[f"{x}-{y}"] = compare_pair(ev[x], ev[y], config.evaluation, seed_offset=i)
                            except EvaluationError as exc:
                                rows[f"{x}-{y}"] = {"error": str(exc)}
                        cell["comparisons"][seed] = rows
    return results


def summarize(results, config):
    """Medians over seeds per (family, input, N, variant) and the verdicts per comparison."""
    out = {}
    cap = config.evaluation.selection_fpr_cap
    for (family, inp, n_cal), cell in results.items():
        if not cell["seeds"]:
            continue
        variants = {}
        for v in VARIANTS:
            rows = [s["variants"][v] for s in cell["seeds"].values()]
            variants[v] = {
                "n_models": len(rows), "roc_auc": med([r["roc_auc"] for r in rows]), "pr_auc": med([r["pr_auc"] for r in rows]),
                "fpr": med([r["fpr"] for r in rows]), "recall": med([r["recall"] for r in rows]), "f1": med([r["f1"] for r in rows]),
                "event_sensitivity": med([r["events"]["sensitivity"] for r in rows]), "false_alarms_per_hour": med([r["events"]["false_alarms_per_hour"] for r in rows]),
                "threshold_sd": med([r["threshold_sd"] for r in rows]),
            }
            variants[v]["admitted"] = bool(np.isfinite(variants[v]["fpr"]) and variants[v]["fpr"] <= cap)
        verdicts = {}
        for x, y in COMPARISONS:
            per = [c[f"{x}-{y}"] for c in cell["comparisons"].values() if "error" not in c[f"{x}-{y}"]]
            if per:
                verdicts[f"{x}-{y}"] = {m: seed_verdict([p[m] for p in per], config.evaluation.seed_agreement) for m in ("roc_auc", "pr_auc")}
        out[(family, inp, n_cal)] = {"variants": variants, "verdicts": verdicts, "skipped_records": sorted(cell["skipped"]), "n_seeds": len(cell["seeds"])}
    return out


def print_summary(summary, config, center=None):
    cap = config.evaluation.selection_fpr_cap
    for n_cal in sorted({k[2] for k in summary}):
        print(f"== calibration of {n_cal} cycles per record{'' if center is None else f' (centre from the first {center})'}; MIT-BIH val; admitted = median share of normal cycles flagged <= {cap}")
        print(f"   {'model':<16} {'var':<4} {'AUC':>6} {'PR-AUC':>7} {'FPR':>6} {'recall':>7} {'F1':>6} {'event sens.':>12} {'false alarms/h':>15} {'thr. sd':>8}  admitted")
        for (family, inp, n), s in summary.items():
            if n != n_cal:
                continue
            for v in VARIANTS:
                r = s["variants"][v]
                print(f"   {family + ' ' + inp:<16} {v:<4} {r['roc_auc']:6.3f} {r['pr_auc']:7.3f} {r['fpr']:6.3f} {r['recall']:7.3f} {r['f1']:6.3f} {r['event_sensitivity']:12.3f} "
                      f"{r['false_alarms_per_hour']:15.1f} {r['threshold_sd']:8.3f}  {'yes' if r['admitted'] else 'no'}")
        print("   comparisons by the rule of TD-49 (paired bootstrap over records, per seed; a - b):")
        for (family, inp, n), s in summary.items():
            if n != n_cal or family not in NN:
                continue
            for name, v in s["verdicts"].items():
                a = v["roc_auc"]
                print(f"   {family + ' ' + inp:<16} {name:<6} AUC diff {a['mean_diff']:+.4f} ({a['min_diff']:+.4f} .. {a['max_diff']:+.4f}): {a['verdict']} (gain {a['n_gain']}, loss {a['n_loss']} of {a['n_seeds']} seeds)")
            if s["skipped_records"]:
                print(f"   {family + ' ' + inp:<16} records left out (too few calibration cycles): {', '.join(s['skipped_records'])}")
        print()


def write_outputs(out_dir, results, summary, config, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    dump = []
    for (family, inp, n_cal), cell in results.items():
        dump.append({"family": family, "input": inp, "n_cal": n_cal, "skipped_records": sorted(cell["skipped"]),
                     "seeds": {str(k): v for k, v in cell["seeds"].items()}, "comparisons": {str(k): v for k, v in cell["comparisons"].items()}})
    meta = {"step": "6.5", "split": "mitbih val", "bootstrap_n": config.evaluation.bootstrap_n, "n_cal": args.n_cal, "n_center": args.n_center, "compare": not args.no_compare, "seeds": args.seeds,
            "rule": {"fpr_cap": config.evaluation.selection_fpr_cap, "seed_agreement": config.evaluation.seed_agreement}}
    (out_dir / "results.json").write_text(json.dumps(clean({**meta, "cells": dump, "summary": [{"family": k[0], "input": k[1], "n_cal": k[2], **v} for k, v in summary.items()]}), indent=1, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "input", "n_cal", "variant", "n_models", "roc_auc", "pr_auc", "fpr", "recall", "f1", "event_sensitivity", "false_alarms_per_hour", "threshold_sd", "admitted"])
        for (family, inp, n_cal), s in summary.items():
            for v, r in s["variants"].items():
                w.writerow([family, inp, n_cal, v, r["n_models"], r["roc_auc"], r["pr_auc"], r["fpr"], r["recall"], r["f1"], r["event_sensitivity"], r["false_alarms_per_hour"], r["threshold_sd"], r["admitted"]])
    with (out_dir / "comparisons.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "input", "n_cal", "comparison", "metric", "n_seeds", "n_gain", "n_loss", "verdict", "mean_diff", "min_diff", "max_diff"])
        for (family, inp, n_cal), s in summary.items():
            for name, v in s["verdicts"].items():
                for m, r in v.items():
                    w.writerow([family, inp, n_cal, name, m, r["n_seeds"], r["n_gain"], r["n_loss"], r["verdict"], r["mean_diff"], r["min_diff"], r["max_diff"]])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", required=True, help="synthetic dataset directory (its val records give the threshold of the variant T0)")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--baselines", default="models/baselines")
    parser.add_argument("--autoencoders", default="models/autoencoders")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--n-cal", nargs="+", type=int, default=[5, 10], help="numbers of calibration cycles to try")
    parser.add_argument("--n-center", type=int, default=None, help="cycles for the recentring (the first ones of the calibration cycles; default: all of them). With --n-cal 30 60 120 --n-center 10 the centre comes from 10 cycles and the threshold from 30-120 (step 6.5b)")
    parser.add_argument("--no-compare", action="store_true", help="skip the paired bootstrap comparisons (the operating points and the AUC values are still given): minutes instead of an hour")
    parser.add_argument("--no-reference", action="store_true", help="leave out PCA and Isolation Forest")
    parser.add_argument("--bootstrap-n", type=int, default=None, help="resamples for the intervals (default: configs/evaluation.yaml)")
    parser.add_argument("--out", default="experiments/transfer")
    args = parser.parse_args()
    try:
        config = load_config()
        if args.bootstrap_n:
            config = replace(config, evaluation=replace(config.evaluation, bootstrap_n=args.bootstrap_n))
        if min(args.n_cal) < 3:
            raise EvaluationError("a calibration needs at least 3 cycles")
        if args.n_center is not None and not 1 <= args.n_center <= min(args.n_cal):
            raise EvaluationError("--n-center must be between 1 and the smallest --n-cal")
        mit = load_protocol(args.protocol)["splits"]
        mit_val = load_sets(args.cycles, [f"mitbih_{r}" for r in mit["val"]])  # the test records are never read here
        syn_val = load_sets(args.cycles, load_splits(args.synthetic)["val"])
        results = run(args, config, mit_val, syn_val)
        summary = summarize(results, config)
        if not summary:
            raise ModelError("no pair of models (synthetic and mitbih) found: train them with train_autoencoder.py --seeds first")
        print_summary(summary, config, args.n_center)
        write_outputs(Path(args.out), results, summary, config, args)
        print(f"written: {Path(args.out) / 'results.json'}, summary.csv, comparisons.csv")
    except (ConfigError, DatasetError, ModelError, EvaluationError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
