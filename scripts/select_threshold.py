"""Choice of the threshold method (Phase 6, step 6.4; TD-48).

    python scripts\\select_threshold.py --synthetic data\\generated\\quality_eval
    python scripts\\select_threshold.py --synthetic data\\generated\\quality_eval --save

For every saved model (Dense and Conv autoencoders, 5 seeds, inputs A and C (V1); PCA and Isolation Forest for reference) and every method (fixed, pct,
mean+3sd, best-F1) the threshold of each VALIDATION record is calculated on the OTHER val records of the branch (leave one record out), so the numbers are not
optimistic because of the threshold. The early stopping of the models used the normal cycles of the same val records, so a small optimism is left; the test
split is not opened here (R-04). The rule is fixed in advance (TD-48): only methods without labels are candidates; admitted if the median held-out share of
normal cycles flagged is at most `selection_fpr_cap` (configs\\evaluation.yaml, 0.03); the highest median F1 wins, ties (within `selection_f1_tie`) go to the
order pct > mean+3sd > fixed; if none is admitted no method is chosen. best-F1 is shown as a reference (it uses labels). The choice is made on the autoencoders.
With --save every model of the branch gets its thresholds calculated on ALL val records of the branch and the chosen method (`selected_method`) in its JSON.
Results go to --out (results.json, summary.csv). Event metrics use the settings of step 6.2.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_protocol, load_splits
from ecg_phase_ai.evaluation import ALL_METHODS, EvaluationError, evaluate_held_out, method_threshold, score_record, select_method
from ecg_phase_ai.models import ModelError, load_model_checked, write_selected_method, write_thresholds
from ecg_phase_ai.models.preliminary import load_sets

PRIMARY = ("dense_ae", "conv_ae")
REFERENCE = ("pca", "iforest")
INPUTS = ("a", "c_v1")


def find_stem(branch, family, inp, seed, args):
    base, suffix = (Path(args.autoencoders), ".pt") if family in PRIMARY else (Path(args.baselines), ".joblib")
    stem = base / (f"{branch}_{family}_{inp}" + (f"_s{seed}" if family in PRIMARY else ""))
    return stem if stem.with_suffix(suffix).exists() else None


def med(values):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return float(np.median(v)) if len(v) else float("nan")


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


def run_branch(branch, cal_name, cal_sets, args, config):
    if len(cal_sets) < 2:
        return {"error": f"leave one record out needs at least 2 {cal_name} records, this branch has {len(cal_sets)}"}
    models, per_model = [], {m: [] for m in ALL_METHODS}
    for family in (*PRIMARY, *REFERENCE):
        for inp in INPUTS:
            for seed in (args.seeds if family in PRIMARY else [None]):
                stem = find_stem(branch, family, inp, seed, args)
                if stem is None:
                    continue
                print(f"   [{__import__('time').strftime('%H:%M:%S')}] {branch}: {family} {inp} seed {seed} ...", file=sys.stderr, flush=True)
                model = load_model_checked(stem, config)
                recs = [r for r in (score_record(model, cs) for cs in cal_sets) if r is not None]
                try:
                    results = {m: evaluate_held_out(recs, m, config) for m in ALL_METHODS}
                except EvaluationError as exc:
                    print(f"   (!) {stem.name} skipped: {exc}", file=sys.stderr)
                    continue
                models.append({"family": family, "input": inp, "seed": seed, "stem": str(stem), "records": recs, "results": results})
                if family in PRIMARY:
                    for m in ALL_METHODS:
                        per_model[m].append(results[m])
    if not any(x["family"] in PRIMARY for x in models):
        return {"error": "no saved autoencoder found for this branch (train with train_autoencoder.py --seeds first)"}
    selection = select_method({m: v for m, v in per_model.items()}, config.evaluation.selection_fpr_cap, config.evaluation.selection_f1_tie)
    return {"cal_name": cal_name, "models": models, "selection": selection, "per_model": per_model}


def print_branch(branch, out, config):
    if "error" in out:
        print(f"== branch {branch}: {out['error']}\n")
        return
    sel = out["selection"]
    print(f"== branch {branch}: thresholds of each val record from the other {out['cal_name']} records (leave one record out); cap on the median FPR {config.evaluation.selection_fpr_cap}")
    print(f"   {'method':<9} {'label-free':>10} {'median FPR':>11} {'median recall':>14} {'median F1':>10} {'event sens.':>12} {'false alarms/h':>15} {'threshold sd':>13}  admitted")
    for m in ALL_METHODS:
        rs = out["per_model"][m]
        row = sel["methods"][m]
        print(f"   {m:<9} {'yes' if row['label_free'] else 'no (ref.)':>10} {med([r['fpr'] for r in rs]):11.3f} {med([r['recall'] for r in rs]):14.3f} {med([r['f1'] for r in rs]):10.3f} "
              f"{med([r['events']['sensitivity'] for r in rs]):12.3f} {med([r['events']['false_alarms_per_hour'] for r in rs]):15.1f} {med([r['threshold_sd'] for r in rs]):13.3f}  {'yes' if row['admitted'] else 'no'}")
    print(f"   -> selected: {sel['selected']}  ({sel['reason']})")
    ref = [x for x in out["models"] if x["family"] in REFERENCE]
    if ref:
        print("   baselines for reference (held-out FPR / F1): " + "; ".join(
            f"{x['family']} {x['input']} " + " ".join(f"{m} {x['results'][m]['fpr']:.2f}/{x['results'][m]['f1']:.2f}" for m in ('pct', 'mean+3sd')) for x in ref))
    print()


def save_all(branch, out, config, selection_info):
    sel = out["selection"]
    for x in out["models"]:
        recs = x["records"]
        values = {m: method_threshold(m, recs, config.thresholds) for m in ALL_METHODS}
        source = {"branch": branch, "calibration_set": out["cal_name"], "calibration_records": [r.record for r in recs], "step": "6.4",
                  "n_clean_normal_cycles": int(sum(r.clean.sum() for r in recs)), "percentile": config.thresholds.percentile, "std_factor": config.thresholds.std_factor,
                  "unit": "standardized reconstruction error (1.0 = predicting the training mean)"}
        write_thresholds(Path(x["stem"]), values, source)
        write_selected_method(Path(x["stem"]), sel["selected"], selection_info)


def write_outputs(out_dir, results, config):
    out_dir.mkdir(parents=True, exist_ok=True)
    dump = {}
    for br, o in results.items():
        if "error" in o:
            dump[br] = o
            continue
        dump[br] = {"calibration_set": o["cal_name"], "selection": o["selection"], "models": [
            {k: x[k] for k in ("family", "input", "seed")} | {"results": {m: {k: v for k, v in r.items()} for m, r in x["results"].items()}} for x in o["models"]]}
    (out_dir / "results.json").write_text(json.dumps(clean({"step": "6.4", "split": "val", "rule": {"fpr_cap": config.evaluation.selection_fpr_cap, "f1_tie": config.evaluation.selection_f1_tie}, "results": dump}), indent=1, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["branch", "family", "input", "seed", "method", "n", "recall", "fpr", "precision", "f1", "threshold_mean", "threshold_sd", "event_sensitivity", "false_alarms_per_hour", "latency_median_s"])
        for br, o in results.items():
            for x in o.get("models", []):
                for m, r in x["results"].items():
                    e = r["events"]
                    w.writerow([br, x["family"], x["input"], x["seed"], m, r["n"], r["recall"], r["fpr"], r["precision"], r["f1"], r["threshold_mean"], r["threshold_sd"], e["sensitivity"], e["false_alarms_per_hour"], e["latency_median_s"]])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", default=None, help="synthetic dataset directory (needed for the branch synthetic)")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--baselines", default="models/baselines")
    parser.add_argument("--autoencoders", default="models/autoencoders")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--branches", nargs="+", default=["mitbih", "synthetic"], choices=["synthetic", "mitbih"])
    parser.add_argument("--out", default="experiments/threshold_selection")
    parser.add_argument("--save", action="store_true", help="write thresholds (all val records of the branch) and the chosen method into the JSON of every model")
    args = parser.parse_args()
    try:
        config = load_config()
        mit = load_protocol(args.protocol)["splits"]
        mit_val = load_sets(args.cycles, [f"mitbih_{r}" for r in mit["val"]])  # the test records are never read here
        syn_val = load_sets(args.cycles, load_splits(args.synthetic)["val"]) if args.synthetic else None
        if "synthetic" in args.branches and syn_val is None:
            raise ModelError("the branch synthetic needs --synthetic")
        results = {}
        for branch in args.branches:
            cal_name, cal_sets = ("synthetic val", syn_val) if branch == "synthetic" else ("MIT-BIH val", mit_val)
            results[branch] = run_branch(branch, cal_name, cal_sets, args, config)
            print_branch(branch, results[branch], config)
            if args.save and "error" not in results[branch]:
                info = {"step": "6.4", "rule": "TD-48", "fpr_cap": config.evaluation.selection_fpr_cap, "f1_tie": config.evaluation.selection_f1_tie,
                        "reason": results[branch]["selection"]["reason"], "median_by_method": clean({m: {k: v for k, v in r.items() if k in ("median_fpr", "median_f1")} for m, r in results[branch]["selection"]["methods"].items()})}
                save_all(branch, results[branch], config, info)
                print(f"   thresholds and the chosen method saved into {len(results[branch]['models'])} model files of the branch {branch}\n")
            write_outputs(Path(args.out), results, config)
        print(f"written: {Path(args.out) / 'results.json'}, summary.csv")
    except (ConfigError, DatasetError, ModelError, EvaluationError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
