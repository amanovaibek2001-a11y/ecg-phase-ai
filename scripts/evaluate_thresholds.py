"""Thresholds on the anomaly score of the trained models, looked at on validation data (Phase 5, step 5.5; TD-43; SRS 9.7).

    python scripts\\evaluate_thresholds.py --synthetic data\\generated\\quality_eval

Loads the models of train_baselines.py (`models\\baselines`: PCA on A and C(V1)) and of train_autoencoder.py (`models\\autoencoders`: Dense and
Conv on A and C(V1), seed --seed), scores the cycles of the val records and applies five thresholds (configs\\thresholds.yaml):
  fixed        1.0 in the units of the standardized error (= predicting the mean of the training cycles)
  pct          the 99th percentile of the scores of the clean normal val cycles (no labels)
  mean+3sd     mean + 3 standard deviations of the same scores (no labels)
  best-F1      the threshold with the best F1 on the labelled val cycles (uses labels)
  adaptive     pct x (median score of the first 30 cycles of the record / median score of the normal val cycles), within 0.5-2 (experimental)
The thresholds of a branch come from the val records of that branch: synthetic val in the branch synthetic (then they are applied to the MIT-BIH val
records too: a real transfer, nothing of MIT-BIH was used), MIT-BIH val in the branch mitbih. Marked `*`: the threshold was derived from the very
cycles it is evaluated on (optimistic). Cycle level only (flagged / not flagged; normal against pathology; artifacts left out): false alarms per hour,
detection latency, confirmation and hysteresis are Phase 6 and 7. The test split is not available (R-04). Nothing here is an experimental result.
With --save the computed thresholds (fixed, pct, mean+3sd, best-F1) and where they come from are written into the JSON of every model; the method
is NOT selected there (that is Phase 6). Models are loaded with a check that they fit the current configuration (SRS 27.4).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_protocol, load_splits
from ecg_phase_ai.detection import (
    ThresholdError,
    adaptive_ratio,
    apply_threshold,
    best_f1_threshold,
    fixed_threshold,
    mean_std_threshold,
    percentile_threshold,
)
from ecg_phase_ai.features import LABEL_NORMAL, LABEL_PATHOLOGY, normal_train_mask
from ecg_phase_ai.models import ModelError, load_model_checked, usable_rows, write_thresholds
from ecg_phase_ai.models.preliminary import load_sets

SPECS = (("pca_a", "baselines"), ("pca_c_v1", "baselines"), ("dense_ae_a", "ae"), ("dense_ae_c_v1", "ae"), ("conv_ae_a", "ae"), ("conv_ae_c_v1", "ae"))
METHODS = ("fixed", "pct", "mean+3sd", "best-F1", "adaptive")


def load_any(branch, name, kind, args, config):
    """(model, stem) of the spec or (None, None); autoencoders are looked for with and without the seed suffix. Loading checks that the model
    fits the current configuration (models trained before step 5.6 have no snapshot and are refused: train them again)."""
    if kind == "baselines":
        stems = [Path(args.baselines) / f"{branch}_{name}"]
        found = [st for st in stems if st.with_suffix(".joblib").exists()]
    else:
        stems = [Path(args.autoencoders) / f"{branch}_{name}_s{args.seed}", Path(args.autoencoders) / f"{branch}_{name}"]
        found = [st for st in stems if st.with_suffix(".pt").exists()]
    return (load_model_checked(found[0], config), found[0]) if found else (None, None)


def collect(model, sets):
    """Per record: scores of all usable cycles in time order, labels, mask of the clean normal cycles."""
    pv = model.phase_variant if model.input_variant != "a" else None
    out = []
    for cs in sets:
        rows = np.flatnonzero(usable_rows(cs, model.input_variant, model.phase_variant))
        if len(rows) == 0:
            continue
        out.append({"scores": model.score(cs, rows), "label": cs.label[rows], "clean": normal_train_mask(cs, pv)[rows]})
    return out


def pooled(records, key):
    return np.concatenate([r[key] for r in records]) if records else np.zeros(0)


def thresholds_from(cal, config):
    normal = pooled(cal, "scores")[pooled(cal, "clean").astype(bool)]
    use = np.isin(pooled(cal, "label"), (LABEL_NORMAL, LABEL_PATHOLOGY))
    s, y = pooled(cal, "scores")[use], pooled(cal, "label")[use] == LABEL_PATHOLOGY
    return {"fixed": fixed_threshold(config.thresholds), "pct": percentile_threshold(normal, config.thresholds),
            "mean+3sd": mean_std_threshold(normal, config.thresholds), "best-F1": best_f1_threshold(s, y), "median": float(np.median(normal))}


def evaluate(records, th, config):
    """{method: Outcome} on the normal and pathology cycles of the records."""
    out = {}
    for method in METHODS:
        s_all, y_all, t_all = [], [], []
        for r in records:
            use = np.isin(r["label"], (LABEL_NORMAL, LABEL_PATHOLOGY))
            t = th["pct"] * adaptive_ratio(r["scores"], th["median"], config.thresholds) if method == "adaptive" else th[method]
            s_all.append(r["scores"][use])
            y_all.append(r["label"][use] == LABEL_PATHOLOGY)
            t_all.append(np.full(int(use.sum()), t))
        out[method] = apply_threshold(np.concatenate(s_all), np.concatenate(y_all), np.concatenate(t_all))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", default=None, help="synthetic dataset directory (needed for the branch synthetic)")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--baselines", default="models/baselines")
    parser.add_argument("--autoencoders", default="models/autoencoders")
    parser.add_argument("--seed", type=int, default=42, help="seed suffix of the autoencoder files trained with several seeds")
    parser.add_argument("--branches", nargs="+", default=["synthetic", "mitbih"], choices=["synthetic", "mitbih"])
    parser.add_argument("--save", action="store_true", help="write the thresholds into the JSON of every model")
    args = parser.parse_args()
    try:
        config = load_config()
        mit = load_protocol(args.protocol)["splits"]
        mit_val = load_sets(args.cycles, [f"mitbih_{r}" for r in mit["val"]])
        syn_val = load_sets(args.cycles, load_splits(args.synthetic)["val"]) if args.synthetic else None
        if "synthetic" in args.branches and syn_val is None:
            raise ModelError("the branch synthetic needs --synthetic")
        print("fixed = {:.2f}; pct = P{:g} of the clean normal val scores; mean+3sd = mean + {:g} sd; adaptive = pct x record ratio ({} cycles, {}-{})".format(
            config.thresholds.fixed_value, config.thresholds.percentile, config.thresholds.std_factor, config.thresholds.adaptive_cycles,
            config.thresholds.adaptive_min_ratio, config.thresholds.adaptive_max_ratio))
        print("* = the threshold was derived from the cycles it is evaluated on (optimistic). rec = share of pathology cycles flagged, fpr = share of normal cycles flagged.\n")
        for branch in args.branches:
            cal_name, cal_sets = ("synthetic val", syn_val) if branch == "synthetic" else ("MIT-BIH val", mit_val)
            evals = [("synthetic val", syn_val)] if branch == "synthetic" else []
            evals.append(("MIT-BIH val", mit_val))
            print(f"== branch {branch}: thresholds from the {cal_name} records")
            for name, kind in SPECS:
                model, stem = load_any(branch, name, kind, args, config)
                if model is None:
                    print(f"   {name}: no saved model found (run train_baselines.py or train_autoencoder.py first)")
                    continue
                cal = collect(model, cal_sets)
                th = thresholds_from(cal, config)
                print(f"   {name}  thresholds: " + "  ".join(f"{m} {th[m]:.3f}" for m in METHODS[:4]))
                if args.save:
                    write_thresholds(stem, {m: th[m] for m in METHODS[:4]}, {
                        "branch": branch, "calibration_set": cal_name, "calibration_records": [cs.record_id for cs in cal_sets],
                        "n_clean_normal_cycles": int(pooled(cal, "clean").sum()), "percentile": config.thresholds.percentile,
                        "std_factor": config.thresholds.std_factor, "unit": "standardized reconstruction error (1.0 = predicting the training mean)"})
                    print(f"      thresholds saved into {stem.with_suffix('.json')}")
                for ev_name, ev_sets in evals:
                    res = evaluate(cal if ev_sets is cal_sets else collect(model, ev_sets), th, config)
                    star = "*" if ev_sets is cal_sets else " "
                    print(f"      on {ev_name}{star if star == '*' else ''}")
                    for m in METHODS:
                        o = res[m]
                        mark = "*" if star == "*" and m != "fixed" else " "
                        print(f"        {m:<9}{mark} rec {o.recall:.3f}  fpr {o.fpr:.3f}  precision {o.precision:.3f}  F1 {o.f1:.3f}   (n {o.n}, pathology {100 * o.n_pathology / o.n:.1f}%)")
            print()
    except (ConfigError, DatasetError, ModelError, ThresholdError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
