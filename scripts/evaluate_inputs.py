"""Exp. 3: raw ECG (A) against phase features (B) and both (C), on the validation records (Phase 6, step 6.3; TD-47; METHODOLOGY 11 and 12).

    python scripts\\evaluate_inputs.py --synthetic data\\generated\\quality_eval --seeds 42 43 44 45 46

Needs the models of train_baselines.py (`models\\baselines`) and of train_autoencoder.py (`models\\autoencoders`, trained with --seeds, so the files carry
the suffix _s<seed>): Dense on A, B, C (V1), Conv on A, C (V1), and optionally C (V2). Looks at the VALIDATION records only: the test split is not opened (R-04).
Two branches as before: mitbih (trained and looked at on MIT-BIH) and synthetic (trained on synthetic; looked at on synthetic val and on MIT-BIH val).
For every model and seed: ROC-AUC and PR-AUC; recall, FPR, precision and F1 at a REFERENCE threshold (P99 of the clean normal scores of the calibration
val records of the branch; a number marked * was derived from the cycles it is evaluated on, so it is optimistic; the choice of the threshold method is
step 6.4); and event metrics of step 6.2 at the same threshold. For the pairs C-A, B-A, C-B (and C(V2)-A when its models exist): the difference of the
metric on the cycles BOTH models can score, with a paired bootstrap interval over RECORDS, one per seed, and the verdict of the rule fixed in TD-47:
"gain shown" / "loss shown" only if the interval excludes 0 with the same sign in at least 80 % of the seeds (4 of 5); otherwise "not shown" (which does not
mean "no difference"). Results are written to --out (results.json and the two CSV files) after every branch; progress goes to stderr. Nothing here tunes anything; the numbers are measured, with the
limits of the data: 8 MIT-BIH val records, about 90 synthetic pathology cycles, strict labels (R-34), one training run per seed.
"""

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_protocol, load_splits
from ecg_phase_ai.detection import percentile_threshold
from ecg_phase_ai.evaluation import (
    EvaluationError,
    bootstrap_event_summary,
    compare_pair,
    cycle_metrics,
    evaluate_record_events,
    pool_events,
    score_record,
    seed_verdict,
    spread,
)
from ecg_phase_ai.models import ModelError, load_model_checked
from ecg_phase_ai.models.preliminary import load_sets

# family -> (folder key, inputs available)
FAMILIES = {"pca": "baselines", "iforest": "baselines", "dense_ae": "ae", "conv_ae": "ae"}
INPUTS = {"dense_ae": ("a", "b_v1", "c_v1", "c_v2"), "conv_ae": ("a", "c_v1", "c_v2"), "pca": ("a", "b_v1", "c_v1", "c_v2"), "iforest": ("a", "b_v1", "c_v1", "c_v2")}
PAIRS = (("c_v1", "a"), ("b_v1", "a"), ("c_v1", "b_v1"), ("c_v2", "a"))


def find_stem(branch, family, inp, seed, args):
    base = Path(args.baselines if FAMILIES[family] == "baselines" else args.autoencoders)
    name = f"{branch}_{family}_{inp}" + (f"_s{seed}" if seed is not None else "")
    suffix = ".joblib" if FAMILIES[family] == "baselines" else ".pt"
    stem = base / name
    return stem if stem.with_suffix(suffix).exists() else None


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def metrics_of(scored, cal, config):
    """Cycle and event metrics of one model on the scored records, at the reference threshold from `cal` (the scored calibration records)."""
    normal = np.concatenate([r.scores[r.clean.astype(bool)] for r in cal])
    thr = percentile_threshold(normal, config.thresholds)
    s, y = np.concatenate([r.scores for r in scored]), np.concatenate([r.label for r in scored])
    row = {"threshold": thr, **cycle_metrics(s, y, thr)}
    results = [evaluate_record_events(r.record, r.label, r.r_s, r.rr_next_s, r.known_s, r.scores, thr, config.evaluation) for r in scored]
    row["events"] = pool_events(results)
    try:
        row["events_ci"] = {k: v for k, v in bootstrap_event_summary(results, config.evaluation).items() if k != "estimate"}
    except EvaluationError as exc:
        row["events_ci"] = {"error": str(exc)}
    return row


def run_branch(branch, cal_name, cal_sets, evals, args, config):
    """{eval name: {family: {...}}} for one branch."""
    out = {}
    for ev_name, ev_sets in evals:
        out[ev_name] = {}
        for family in FAMILIES:
            print(f"   [{time.strftime('%H:%M:%S')}] {branch}: evaluating {family} on {ev_name} ...", file=sys.stderr, flush=True)
            fam = {"inputs": {}, "comparisons": {}}
            seeds = [None] if FAMILIES[family] == "baselines" else args.seeds
            scored = {}  # (input, seed) -> scored records
            for inp in INPUTS[family]:
                per_seed = {}
                for seed in seeds:
                    stem = find_stem(branch, family, inp, seed, args)
                    if stem is None:
                        continue
                    model = load_model_checked(stem, config)
                    cal = [x for x in (score_record(model, cs) for cs in cal_sets) if x is not None]
                    sc = [x for x in (score_record(model, cs) for cs in ev_sets) if x is not None]
                    if not cal or not sc:
                        continue
                    scored[(inp, seed)] = sc
                    per_seed[str(seed)] = metrics_of(sc, cal, config)
                if per_seed:
                    fam["inputs"][inp] = {"seeds": per_seed, "summary": {m: spread([v[m] for v in per_seed.values()]) for m in ("roc_auc", "pr_auc", "recall", "fpr", "f1")}}
            for x, y in PAIRS:
                rows = {}
                for i, seed in enumerate(seeds):
                    if (x, seed) in scored and (y, seed) in scored:
                        try:
                            rows[str(seed)] = compare_pair(scored[(x, seed)], scored[(y, seed)], config.evaluation, seed_offset=i)
                        except EvaluationError as exc:
                            rows[str(seed)] = {"error": str(exc)}
                good = {k: v for k, v in rows.items() if "error" not in v}
                if good:
                    fam["comparisons"][f"{x} - {y}"] = {"seeds": rows, "verdict": {m: seed_verdict([v[m] for v in good.values()], config.evaluation.seed_agreement) for m in ("roc_auc", "pr_auc")}}
            if fam["inputs"]:
                out[ev_name][family] = fam
    return out


def print_branch(branch, cal_name, result):
    print(f"== branch {branch}; reference threshold = P99 of the clean normal scores of the {cal_name} records")
    for ev_name, fams in result.items():
        star = "*" if (ev_name == cal_name) else " "
        print(f"-- evaluated on {ev_name}{star}")
        for family, fam in fams.items():
            print(f"   {family}")
            for inp, d in fam["inputs"].items():
                sm = d["summary"]
                print(f"      {inp:<5} AUC {sm['roc_auc']['mean']:.3f} ({sm['roc_auc']['min']:.3f}-{sm['roc_auc']['max']:.3f})  PR {sm['pr_auc']['mean']:.3f}  recall{star} {sm['recall']['mean']:.3f}  fpr{star} {sm['fpr']['mean']:.3f}  seeds {sm['roc_auc']['n']}")
            for pair, c in fam["comparisons"].items():
                v = c["verdict"]["roc_auc"]
                any_row = next(iter(c["seeds"].values()))
                low = [r["roc_auc"].get("low") for r in c["seeds"].values() if "roc_auc" in r and r["roc_auc"].get("low") is not None]
                high = [r["roc_auc"].get("high") for r in c["seeds"].values() if "roc_auc" in r and r["roc_auc"].get("high") is not None]
                span = f"interval over records {min(low):+.3f}..{max(high):+.3f}" if low else "no interval"
                print(f"      {pair:<10} dAUC {v['mean_diff']:+.4f} (seeds {v['min_diff']:+.4f}..{v['max_diff']:+.4f}); {span}; gain {v['n_gain']}/{v['n_seeds']}, loss {v['n_loss']}/{v['n_seeds']} -> {v['verdict']}  (common cycles {any_row.get('n_common', '?')})")
        print()


def write_outputs(out_dir, results, config):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(clean({"step": "6.3", "split": "val", "seeds_rule": {"agreement": config.evaluation.seed_agreement}, "evaluation_config": vars(config.evaluation), "results": results}), indent=1, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "inputs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["branch", "evaluated_on", "family", "input", "seed", "n", "pathology_share", "roc_auc", "pr_auc", "threshold", "recall", "fpr", "precision", "f1", "event_sensitivity", "false_alarms_per_hour", "latency_median_s"])
        for br, evs in results.items():
            for ev, fams in evs.items():
                for fam, d in fams.items():
                    for inp, di in d["inputs"].items():
                        for seed, m in di["seeds"].items():
                            e = m["events"]
                            w.writerow([br, ev, fam, inp, seed, m["n"], round(m["pathology_share"], 4), m["roc_auc"], m["pr_auc"], m["threshold"], m["recall"], m["fpr"], m["precision"], m["f1"], e["sensitivity"], e["false_alarms_per_hour"], e["latency_median_s"]])
    with (out_dir / "comparisons.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["branch", "evaluated_on", "family", "pair", "metric", "seed", "n_common", "n_pathology_common", "a", "b", "diff", "low", "high"])
        for br, evs in results.items():
            for ev, fams in evs.items():
                for fam, d in fams.items():
                    for pair, c in d["comparisons"].items():
                        for seed, r in c["seeds"].items():
                            if "error" in r:
                                continue
                            for metric in ("roc_auc", "pr_auc"):
                                m = r[metric]
                                w.writerow([br, ev, fam, pair, metric, seed, r["n_common"], r["n_pathology_common"], m["a"], m["b"], m["diff"], m.get("low"), m.get("high")])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", default=None, help="synthetic dataset directory (needed for the branch synthetic)")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--baselines", default="models/baselines")
    parser.add_argument("--autoencoders", default="models/autoencoders")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--branches", nargs="+", default=["mitbih", "synthetic"], choices=["synthetic", "mitbih"])
    parser.add_argument("--out", default="experiments/exp3")
    parser.add_argument("--bootstrap-n", type=int, default=None, help="resamples of records per interval (default: configs\\evaluation.yaml, 2000); fewer is faster, the number is saved in results.json")
    args = parser.parse_args()
    try:
        config = load_config()
        if args.bootstrap_n:
            config = replace(config, evaluation=replace(config.evaluation, bootstrap_n=args.bootstrap_n))
        mit = load_protocol(args.protocol)["splits"]
        mit_val = load_sets(args.cycles, [f"mitbih_{r}" for r in mit["val"]])  # test records are never read here
        syn_val = load_sets(args.cycles, load_splits(args.synthetic)["val"]) if args.synthetic else None
        if "synthetic" in args.branches and syn_val is None:
            raise ModelError("the branch synthetic needs --synthetic")
        results = {}
        for branch in args.branches:
            cal_name, cal_sets = ("synthetic val", syn_val) if branch == "synthetic" else ("MIT-BIH val", mit_val)
            evals = ([("synthetic val", syn_val)] if branch == "synthetic" else []) + [("MIT-BIH val", mit_val)]
            results[branch] = run_branch(branch, cal_name, cal_sets, evals, args, config)
            print_branch(branch, cal_name, results[branch])
            write_outputs(Path(args.out), results, config)  # after every branch: a stop later does not lose the branches that are done
        print(f"written: {Path(args.out) / 'results.json'}, inputs.csv, comparisons.csv")
        if not any(fams for evs in results.values() for fams in evs.values()):
            print("no saved model found for any branch (run train_baselines.py and train_autoencoder.py --seeds first)", file=sys.stderr)
    except (ConfigError, DatasetError, ModelError, EvaluationError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
