"""Sensitivity to the label rule of MIT-BIH (Phase 6, step 6.6; TD-51; R-34).

    python scripts\\evaluate_label_rules.py

The models of the branch mitbih (Dense and Conv, inputs A and C V1, trained with --seeds) are scored on the MIT-BIH VALIDATION records only (test is not opened,
R-04). The thresholds are those of step 6.4 (method --method, default pct; leave one record out; calculated on the strict clean normal cycles) and do not change.
Only the labels of the evaluated cycles change: S0 strict (TD-28, the main rule), S1 own beat not N, S2 own beat not N, L, R. Nothing is retrained.
Per rule: pathology share, ROC-AUC and PR-AUC (with a bootstrap interval over records, --bootstrap-n), recall, share of normal cycles flagged, F1, event metrics,
the order of the threshold methods by median F1, and a table per record. Rule fixed before the run (TD-51): the conclusions are "sensitive" to the label rule if the
median over the models of the ROC-AUC under S1 or S2 differs from S0 by 0.02 or more (`--sensitive-at`); a descriptive limit, not a test. Results go to --out.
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
from ecg_phase_ai.evaluation import (
    LABEL_FREE,
    RULES,
    EvaluationError,
    bootstrap_by_record,
    held_out_thresholds,
    operating_point,
    pr_auc,
    prevalence,
    relabel,
    roc_auc,
    score_record,
)
from ecg_phase_ai.models import ModelError, load_model_checked
from ecg_phase_ai.models.preliminary import load_sets

NN = ("dense_ae", "conv_ae")
INPUTS = ("a", "c_v1")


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


def one_model(model, cs_list, method, args, config):
    """Per rule: prevalence, AUC (with intervals), operating point at the fixed threshold, per-record rows; and the median F1 of each threshold method."""
    recs, sets = [], []
    for cs in cs_list:
        sr = score_record(model, cs)
        if sr is not None:
            recs.append(sr)
            sets.append(cs)
    th = {m: held_out_thresholds(recs, m, config.thresholds) for m in LABEL_FREE}
    out = {"rules": {}, "f1_by_method": {}}
    for rule in RULES:
        rel = [relabel(r, c, rule) for r, c in zip(recs, sets)]
        s = np.concatenate([r.scores for r in rel])
        y = np.concatenate([r.label for r in rel])
        rid = np.concatenate([np.full(len(r.scores), r.record) for r in rel])
        row = {"prevalence": prevalence(rel), "roc_auc": roc_auc(s, y), "pr_auc": pr_auc(s, y)}
        if args.bootstrap_n:
            for name, fn in (("roc_auc", roc_auc), ("pr_auc", pr_auc)):
                try:
                    b = bootstrap_by_record(s, y, rid, fn, n_boot=args.bootstrap_n, confidence=config.evaluation.confidence, seed=config.evaluation.bootstrap_seed)
                    row[f"{name}_low"], row[f"{name}_high"] = b.low, b.high
                except EvaluationError as exc:
                    row[f"{name}_error"] = str(exc)
        op = operating_point(rel, th[method], method, config)
        row["operating_point"] = {k: op[k] for k in ("n", "n_pathology", "recall", "fpr", "precision", "f1")}
        row["events"] = op["events"]
        per = []
        for r in rel:
            t = th[method][r.record]
            flagged = r.scores >= t
            p, n = r.label == 1, r.label == 0
            per.append({"record": r.record, "n": len(r.label), "share_pathology": float(p.mean()) if len(p) else float("nan"),
                        "recall": float(flagged[p].mean()) if p.any() else float("nan"), "fpr": float(flagged[n].mean()) if n.any() else float("nan")})
        row["records"] = per
        out["rules"][rule] = row
        out["f1_by_method"][rule] = {m: operating_point(rel, th[m], m, config)["f1"] for m in LABEL_FREE}
    return out


def run(args, config, cs_list):
    results = []
    for family in NN:
        for inp in INPUTS:
            for seed in args.seeds:
                stem = Path(args.autoencoders) / f"mitbih_{family}_{inp}_s{seed}"
                if not stem.with_suffix(".pt").exists():
                    continue
                log(f"{family} {inp} seed {seed} ...")
                res = one_model(load_model_checked(stem, config), cs_list, args.method, args, config)
                results.append({"family": family, "input": inp, "seed": seed, **res})
    return results


def summarize(results, args):
    groups = {}
    for r in results:
        groups.setdefault((r["family"], r["input"]), []).append(r)
    out = {}
    for key, rows in groups.items():
        by_rule = {}
        for rule in RULES:
            get = lambda f: med([f(x["rules"][rule]) for x in rows])  # noqa: E731
            by_rule[rule] = {
                "share_pathology": get(lambda r: r["prevalence"]["share"]), "records_over_half": rows[0]["rules"][rule]["prevalence"]["records_over_half"],
                "roc_auc": get(lambda r: r["roc_auc"]), "roc_auc_low": get(lambda r: r.get("roc_auc_low", float("nan"))), "roc_auc_high": get(lambda r: r.get("roc_auc_high", float("nan"))),
                "pr_auc": get(lambda r: r["pr_auc"]), "recall": get(lambda r: r["operating_point"]["recall"]), "fpr": get(lambda r: r["operating_point"]["fpr"]),
                "f1": get(lambda r: r["operating_point"]["f1"]), "event_sensitivity": get(lambda r: r["events"]["sensitivity"]),
                "false_alarms_per_hour": get(lambda r: r["events"]["false_alarms_per_hour"]),
                "f1_by_method": {m: med([x["f1_by_method"][rule][m] for x in rows]) for m in LABEL_FREE},
            }
        diffs = {}
        for rule in ("S1", "S2"):
            d = med([x["rules"][rule]["roc_auc"] - x["rules"]["S0"]["roc_auc"] for x in rows])
            diffs[rule] = {"roc_auc_diff": d, "pr_auc_diff": med([x["rules"][rule]["pr_auc"] - x["rules"]["S0"]["pr_auc"] for x in rows]),
                           "verdict": "sensitive" if np.isfinite(d) and abs(d) >= args.sensitive_at else "robust"}
        out[key] = {"n_models": len(rows), "rules": by_rule, "vs_strict": diffs}
    return out


def print_summary(summary, args, method):
    print(f"== label rules on MIT-BIH val; threshold {method} from the other records (strict clean normal cycles), fixed; sensitive if |ROC-AUC difference to S0| >= {args.sensitive_at}")
    print(f"   {'model':<16} {'rule':<5} {'pathology':>9} {'AUC':>6} {'[low':>7} {'high]':>6} {'PR-AUC':>7} {'recall':>7} {'FPR':>6} {'F1':>6} {'event sens.':>12} {'false alarms/h':>15}  records with >50 % pathology")
    for (family, inp), s in summary.items():
        for rule in RULES:
            r = s["rules"][rule]
            print(f"   {family + ' ' + inp:<16} {rule:<5} {r['share_pathology']:9.3f} {r['roc_auc']:6.3f} {r['roc_auc_low']:7.3f} {r['roc_auc_high']:6.3f} {r['pr_auc']:7.3f} {r['recall']:7.3f} {r['fpr']:6.3f} {r['f1']:6.3f} "
                  f"{r['event_sensitivity']:12.3f} {r['false_alarms_per_hour']:15.1f}  {', '.join(r['records_over_half']) or '-'}")
        for rule in ("S1", "S2"):
            d = s["vs_strict"][rule]
            print(f"   {family + ' ' + inp:<16} {rule}-S0 ROC-AUC {d['roc_auc_diff']:+.4f}, PR-AUC {d['pr_auc_diff']:+.4f}: {d['verdict']}")
    print("   order of the threshold methods by median F1 (best first):")
    for (family, inp), s in summary.items():
        for rule in RULES:
            order = sorted(s["rules"][rule]["f1_by_method"].items(), key=lambda kv: -kv[1])
            print(f"   {family + ' ' + inp:<16} {rule:<5} " + ", ".join(f"{m} {v:.3f}" for m, v in order))
    print()


def write_outputs(out_dir, results, summary, args, config):
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"step": "6.6", "split": "mitbih val", "method": args.method, "bootstrap_n": args.bootstrap_n, "sensitive_at": args.sensitive_at, "seeds": args.seeds}
    (out_dir / "results.json").write_text(json.dumps(clean({**meta, "models": results, "summary": [{"family": k[0], "input": k[1], **v} for k, v in summary.items()]}), indent=1, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "input", "rule", "n_models", "share_pathology", "roc_auc", "roc_auc_low", "roc_auc_high", "pr_auc", "recall", "fpr", "f1", "event_sensitivity", "false_alarms_per_hour", "f1_pct", "f1_mean+3sd", "f1_fixed", "vs_s0_roc_auc_diff", "vs_s0_verdict"])
        for (family, inp), s in summary.items():
            for rule in RULES:
                r, d = s["rules"][rule], s["vs_strict"].get(rule, {})
                w.writerow([family, inp, rule, s["n_models"], r["share_pathology"], r["roc_auc"], r["roc_auc_low"], r["roc_auc_high"], r["pr_auc"], r["recall"], r["fpr"], r["f1"], r["event_sensitivity"],
                            r["false_alarms_per_hour"], r["f1_by_method"]["pct"], r["f1_by_method"]["mean+3sd"], r["f1_by_method"]["fixed"], d.get("roc_auc_diff", ""), d.get("verdict", "")])
    with (out_dir / "records.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "input", "rule", "record", "n", "share_pathology", "recall", "fpr"])
        groups = {}
        for r in results:
            groups.setdefault((r["family"], r["input"]), []).append(r)
        for (family, inp), rows in groups.items():
            for rule in RULES:
                for rec in [p["record"] for p in rows[0]["rules"][rule]["records"]]:
                    ps = [p for x in rows for p in x["rules"][rule]["records"] if p["record"] == rec]
                    w.writerow([family, inp, rule, rec, ps[0]["n"], med([p["share_pathology"] for p in ps]), med([p["recall"] for p in ps]), med([p["fpr"] for p in ps])])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--autoencoders", default="models/autoencoders")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--method", default="pct", choices=list(LABEL_FREE), help="threshold method of step 6.4 (default: the one selected on MIT-BIH)")
    parser.add_argument("--bootstrap-n", type=int, default=300, help="resamples for the AUC intervals over records; 0 = no intervals")
    parser.add_argument("--sensitive-at", type=float, default=0.02)
    parser.add_argument("--out", default="experiments/label_rules")
    args = parser.parse_args()
    try:
        config = load_config()
        config = replace(config, evaluation=replace(config.evaluation, bootstrap_n=max(args.bootstrap_n, 10)))
        mit = load_protocol(args.protocol)["splits"]
        cs_list = load_sets(args.cycles, [f"mitbih_{r}" for r in mit["val"]])  # the test records are never read here
        results = run(args, config, cs_list)
        if not results:
            raise ModelError("no mitbih autoencoder found: train with train_autoencoder.py --seeds first")
        summary = summarize(results, args)
        print_summary(summary, args, args.method)
        write_outputs(Path(args.out), results, summary, args, config)
        print(f"written: {Path(args.out) / 'results.json'}, summary.csv, records.csv")
    except (ConfigError, DatasetError, ModelError, EvaluationError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
