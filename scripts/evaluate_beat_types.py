"""Detection by the type of the own beat (Phase 6, step 6.6b; TD-52; R-34).

    python scripts\\evaluate_beat_types.py

The models of the branch mitbih (Dense and Conv, inputs A and C V1, trained with --seeds), the MIT-BIH VALIDATION records only (test is not opened, R-04) and the
threshold of step 6.4 (method --method, default pct; leave one record out; strict clean normal cycles) as in step 6.6. For every type of own beat (L, R, V, A, ...,
and the group "nonblock" = all except N, L, R): number of cycles and records, share flagged, ROC-AUC against the reference (strict-normal cycles with an own N beat),
with a bootstrap interval over records (--bootstrap-n). Rule fixed before the run (TD-52): a type with at least 30 cycles is "detected" if AUC >= 0.90 and share
flagged >= 0.5; fewer cycles: "too few" (no conclusion). Medians over seeds. A table per record follows. Results go to --out (results.json, summary.csv, records.csv).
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
from ecg_phase_ai.datasets import DatasetError, load_protocol
from ecg_phase_ai.evaluation import BEAT_NAMES, LABEL_FREE, EvaluationError, beat_type_rows, beat_verdict, held_out_thresholds, score_record
from ecg_phase_ai.models import ModelError, load_model_checked
from ecg_phase_ai.models.preliminary import load_sets

NN = ("dense_ae", "conv_ae")
INPUTS = ("a", "c_v1")
MIN_N, AUC_AT, FLAG_AT = 30, 0.90, 0.5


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


def one_model(model, cs_list, args, config):
    recs, sets = [], []
    for cs in cs_list:
        sr = score_record(model, cs)
        if sr is not None:
            recs.append(sr)
            sets.append(cs)
    th = held_out_thresholds(recs, args.method, config.thresholds)
    return beat_type_rows(recs, sets, th, args.bootstrap_n, config.evaluation.confidence, config.evaluation.bootstrap_seed, MIN_N, AUC_AT, FLAG_AT)


def run(args, config, cs_list):
    results = []
    for family in NN:
        for inp in INPUTS:
            for seed in args.seeds:
                stem = Path(args.autoencoders) / f"mitbih_{family}_{inp}_s{seed}"
                if not stem.with_suffix(".pt").exists():
                    continue
                log(f"{family} {inp} seed {seed} ...")
                results.append({"family": family, "input": inp, "seed": seed, **one_model(load_model_checked(stem, config), cs_list, args, config)})
    return results


def summarize(results):
    groups = {}
    for r in results:
        groups.setdefault((r["family"], r["input"]), []).append(r)
    out = {}
    for key, rows in groups.items():
        types = {}
        for g in sorted({g for r in rows for g in r["types"]}, key=lambda x: (x == "nonblock", x)):
            have = [r["types"][g] for r in rows if g in r["types"]]
            n, flagged, auc = med([h["n"] for h in have]), med([h["flagged"] for h in have]), med([h["roc_auc"] for h in have])
            types[g] = {"n": int(n), "n_records": int(med([h["n_records"] for h in have])), "flagged": flagged, "roc_auc": auc,
                        "roc_auc_low": med([h.get("roc_auc_low", float("nan")) for h in have]), "roc_auc_high": med([h.get("roc_auc_high", float("nan")) for h in have]),
                        "verdict": beat_verdict(int(n), auc, flagged, MIN_N, AUC_AT, FLAG_AT)}
        per_record = {}
        for g in types:
            recs = {rec for r in rows if g in r["per_record"] for rec in r["per_record"][g]}
            per_record[g] = {rec: {"n": int(med([r["per_record"][g][rec]["n"] for r in rows if g in r["per_record"] and rec in r["per_record"][g]])),
                                   "flagged": med([r["per_record"][g][rec]["flagged"] for r in rows if g in r["per_record"] and rec in r["per_record"][g]])} for rec in sorted(recs)}
        out[key] = {"n_models": len(rows), "reference": {"n": int(med([r["reference"]["n"] for r in rows])), "flagged": med([r["reference"]["flagged"] for r in rows])}, "types": types, "per_record": per_record}
    return out


def print_summary(summary, method):
    print(f"== detection by the type of the own beat; MIT-BIH val; threshold {method} from the other records, fixed; reference = strict-normal cycles with an own N beat")
    print(f"   rule: with at least {MIN_N} cycles 'detected' if AUC >= {AUC_AT} and share flagged >= {FLAG_AT}; fewer cycles: too few")
    for (family, inp), s in summary.items():
        print(f"   -- {family} {inp}: reference n={s['reference']['n']}, flagged {s['reference']['flagged']:.3f}")
        print(f"   {'type':<9} {'name':<28} {'n':>6} {'records':>8} {'flagged':>8} {'AUC':>6} {'[low':>7} {'high]':>6}  verdict")
        for g, t in s["types"].items():
            print(f"   {g:<9} {BEAT_NAMES.get(g, ''):<28} {t['n']:6d} {t['n_records']:8d} {t['flagged']:8.3f} {t['roc_auc']:6.3f} {t['roc_auc_low']:7.3f} {t['roc_auc_high']:6.3f}  {t['verdict']}")
    print("   per record, share flagged (median over all models) for L, R, V and nonblock:")
    first = next(iter(summary.values()))
    for g in ("L", "R", "V", "nonblock"):
        if g in first["per_record"]:
            cells = []
            for rec in first["per_record"][g]:
                vals = [s["per_record"][g][rec]["flagged"] for s in summary.values() if g in s["per_record"] and rec in s["per_record"][g]]
                n = int(med([s["per_record"][g][rec]["n"] for s in summary.values() if g in s["per_record"] and rec in s["per_record"][g]]))
                cells.append(f"{rec} {med(vals):.2f} (n={n})")
            print(f"   {g:<9} " + "; ".join(cells))
    print()


def write_outputs(out_dir, results, summary, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"step": "6.6b", "split": "mitbih val", "method": args.method, "bootstrap_n": args.bootstrap_n, "seeds": args.seeds, "rule": {"min_n": MIN_N, "auc_at": AUC_AT, "flag_at": FLAG_AT}}
    (out_dir / "results.json").write_text(json.dumps(clean({**meta, "models": results, "summary": [{"family": k[0], "input": k[1], **v} for k, v in summary.items()]}), indent=1, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "input", "type", "name", "n", "n_records", "flagged", "roc_auc", "roc_auc_low", "roc_auc_high", "verdict"])
        for (family, inp), s in summary.items():
            for g, t in s["types"].items():
                w.writerow([family, inp, g, BEAT_NAMES.get(g, ""), t["n"], t["n_records"], t["flagged"], t["roc_auc"], t["roc_auc_low"], t["roc_auc_high"], t["verdict"]])
    with (out_dir / "records.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "input", "type", "record", "n", "flagged"])
        for (family, inp), s in summary.items():
            for g, recs in s["per_record"].items():
                for rec, v in recs.items():
                    w.writerow([family, inp, g, rec, v["n"], v["flagged"]])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--autoencoders", default="models/autoencoders")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--method", default="pct", choices=list(LABEL_FREE))
    parser.add_argument("--bootstrap-n", type=int, default=300, help="resamples for the AUC intervals over records; 0 = no intervals")
    parser.add_argument("--out", default="experiments/beat_types")
    args = parser.parse_args()
    try:
        config = load_config()
        mit = load_protocol(args.protocol)["splits"]
        cs_list = load_sets(args.cycles, [f"mitbih_{r}" for r in mit["val"]])  # the test records are never read here
        results = run(args, replace(config), cs_list)
        if not results:
            raise ModelError("no mitbih autoencoder found: train with train_autoencoder.py --seeds first")
        summary = summarize(results)
        print_summary(summary, args.method)
        write_outputs(Path(args.out), results, summary, args)
        print(f"written: {Path(args.out) / 'results.json'}, summary.csv, records.csv")
    except (ConfigError, DatasetError, ModelError, EvaluationError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
