"""Exp. 4: does a window of K consecutive cycles help, and LSTM against CNN-LSTM, on the VALIDATION records (Phase 6, step 6.9; TD-55; METHODOLOGY 11).

    python scripts\\evaluate_sequence_models.py

Needs the models of train_sequence_models.py (`models\\sequence`, K = 1, 5, 10, inputs A and C(V1), seeds 42-44) and, as the reference of K = 1, the Dense and Conv
autoencoders of train_autoencoder.py (`models\\autoencoders`, same seeds). Looks at the 10 MIT-BIH VALIDATION records only: the test split is not opened (R-04).
Every model is scored on the cycles that have a complete window of the largest K, so that K, the architectures and the inputs are compared on the SAME cycles
(the share of cycles left out is printed). For every model: ROC-AUC and PR-AUC; recall, share of false cycles (FPR), precision and F1 at the percentile threshold
(method of step 6.4) of every record calculated on the OTHER records (leave one record out, no labels). Comparisons, one per seed, paired bootstrap over RECORDS,
the rule of TD-47 (a difference is "shown" only if its interval excludes 0 with the same sign in at least 80 % of the seeds; otherwise "not shown", which does not
mean "no difference"): K = 5 and K = 10 against K = 1; LSTM against CNN-LSTM; K = 1 against Dense and Conv; input C against A. The rule of TD-55 for "K is useful":
the gain is shown for ROC-AUC and PR-AUC and the median FPR at the threshold is not higher than at K = 1. The epochs, the epoch limit and the seconds of every
model are listed: a model that reached the limit of epochs was not stopped by the early stopping. Results go to --out (results.json, models.csv, comparisons.csv).
Nothing here tunes anything. Limits of the data: 10 validation records, strict labels (R-34), 3 seeds, the early stopping of the models used the clean normal
cycles of the same records (a small optimism), no test records (a K that helps here needs a check on data that were not used).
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
from ecg_phase_ai.datasets import DatasetError, load_protocol
from ecg_phase_ai.detection.thresholds import apply_threshold
from ecg_phase_ai.evaluation import (
    EvaluationError,
    compare_pair,
    held_out_thresholds,
    k_useful,
    keep_of,
    restrict,
    score_record,
    score_windows,
    seed_verdict,
    spread,
    training_row,
)
from ecg_phase_ai.evaluation.metrics import pr_auc, roc_auc
from ecg_phase_ai.models import ModelError, load_model_checked
from ecg_phase_ai.models.metadata import read_metadata
from ecg_phase_ai.models.preliminary import load_sets

SEQ = ("lstm_ae", "cnn_lstm_ae")
REFERENCE = {"lstm_ae": "dense_ae", "cnn_lstm_ae": "conv_ae"}  # the architecture the K = 1 model is compared with (same kind of input)
INPUTS = ("a", "c_v1")


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def seq_stem(args, kind, inp, k, seed):
    return Path(args.sequence) / f"mitbih_{kind}_k{k}_{inp}_s{seed}"


def ref_stem(args, family, inp, seed):
    return Path(args.autoencoders) / f"mitbih_{family}_{inp}_s{seed}"


def operating(records, config):
    """Pooled recall, FPR, precision, F1 at the percentile threshold of each record calculated on the other records."""
    th = held_out_thresholds(records, "pct", config.thresholds)
    s = np.concatenate([r.scores for r in records])
    y = np.concatenate([r.label for r in records]) == 1
    t = np.concatenate([np.full(len(r.scores), th[r.record]) for r in records])
    o = apply_threshold(s, y, t)
    return {"recall": o.recall, "fpr": o.fpr, "precision": o.precision, "f1": o.f1}


def model_row(records, config):
    s, y = np.concatenate([r.scores for r in records]), np.concatenate([r.label for r in records])
    return {"n": int(len(s)), "n_pathology": int(y.sum()), "roc_auc": roc_auc(s, y), "pr_auc": pr_auc(s, y), **operating(records, config)}


def compare(scored, a, b, seeds, config):
    """Per seed rows of compare_pair(a, b) and the TD-47 verdicts; a, b are keys of `scored` without the seed."""
    rows = {}
    for i, seed in enumerate(seeds):
        if (*a, seed) in scored and (*b, seed) in scored:
            try:
                rows[str(seed)] = compare_pair(scored[(*a, seed)], scored[(*b, seed)], config.evaluation, seed_offset=i)
            except EvaluationError as exc:
                rows[str(seed)] = {"error": str(exc)}
    good = {k: v for k, v in rows.items() if "error" not in v}
    if not good:
        return {"seeds": rows, "verdict": None}
    return {"seeds": rows, "verdict": {m: seed_verdict([v[m] for v in good.values()], config.evaluation.seed_agreement) for m in ("roc_auc", "pr_auc")}}


def run(args, config):
    mit = load_protocol(args.protocol)["splits"]
    val = load_sets(args.cycles, [f"mitbih_{r}" for r in mit["val"]])  # test records are never read here
    ks = sorted(args.ks)
    kmax = ks[-1]
    scored, training, missing = {}, {}, []
    t0 = time.perf_counter()

    def log(msg):
        print(f"   [{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)

    # 1. score every model (sequence models by the cycles with a complete window; references by all their cycles)
    for inp in INPUTS:
        for kind in SEQ:
            for k in ks:
                for seed in args.seeds:
                    stem = seq_stem(args, kind, inp, k, seed)
                    if not stem.with_suffix(".pt").exists():
                        missing.append(stem.name)
                        continue
                    model = load_model_checked(stem, config)
                    recs = [x for x in (score_windows(model, cs) for cs in val) if x is not None]
                    if recs:
                        scored[(kind, inp, k, seed)] = recs
                        training[(kind, inp, k, seed)] = training_row(read_metadata(stem))
        for family in REFERENCE.values():
            for seed in args.seeds:
                stem = ref_stem(args, family, inp, seed)
                if not stem.with_suffix(".pt").exists():
                    missing.append(stem.name)
                    continue
                model = load_model_checked(stem, config)
                recs = [x for x in (score_record(model, cs) for cs in val) if x is not None]
                if recs:
                    scored[(family, inp, 1, seed)] = recs
                    training[(family, inp, 1, seed)] = training_row(read_metadata(stem))
        log(f"input {inp}: models scored")
    if not any(key[0] in SEQ for key in scored):
        raise ModelError(f"no sequence model found in {args.sequence} (run train_sequence_models.py first)")

    # 2. the common cycles: the cycles that have a complete window of the largest K, per input
    left_out = {}
    for inp in INPUTS:
        base = next((scored[(kind, inp, kmax, s)] for kind in SEQ for s in args.seeds if (kind, inp, kmax, s) in scored), None)
        if base is None:
            continue
        keep = keep_of(base)
        before_key = next(((kind, inp, 1, s) for kind in SEQ for s in args.seeds if (kind, inp, 1, s) in scored), None)
        before = sum(len(r.scores) for r in scored[before_key]) if before_key else None
        for key in [k for k in scored if k[1] == inp]:
            scored[key] = restrict(scored[key], keep)
        kept = sum(len(r.scores) for r in base)
        left_out[inp] = {"cycles_kept": kept, "cycles_before": before, "share_left_out": (1 - kept / before) if before else None, "largest_k": kmax}

    # 3. metrics per model
    models = {key: model_row(recs, config) for key, recs in scored.items()}
    log("metrics done")

    # 4. comparisons
    comparisons = {}
    for inp in INPUTS:
        for kind in SEQ:
            for k in ks:
                if k > 1:
                    comparisons[f"K: {kind} {inp} K={k} - K=1"] = compare(scored, (kind, inp, k), (kind, inp, 1), args.seeds, config)
        for k in ks:
            comparisons[f"architecture: lstm_ae - cnn_lstm_ae {inp} K={k}"] = compare(scored, ("lstm_ae", inp, k), ("cnn_lstm_ae", inp, k), args.seeds, config)
        for kind, ref in REFERENCE.items():
            comparisons[f"reference: {kind} K=1 - {ref} {inp}"] = compare(scored, (kind, inp, 1), (ref, inp, 1), args.seeds, config)
        log(f"input {inp}: comparisons of K, architectures and references done")
    for kind in SEQ:
        for k in ks:
            comparisons[f"phase: {kind} K={k} c_v1 - a"] = compare_inputs(scored, kind, k, args.seeds, config)
    log("comparisons of the inputs done")

    # 5. the rule "K is useful"
    useful = {}
    for inp in INPUTS:
        for kind in SEQ:
            fpr1 = float(np.median([models[(kind, inp, 1, s)]["fpr"] for s in args.seeds if (kind, inp, 1, s) in models] or [float("nan")]))
            for k in ks:
                if k == 1:
                    continue
                c = comparisons[f"K: {kind} {inp} K={k} - K=1"]
                fprk = float(np.median([models[(kind, inp, k, s)]["fpr"] for s in args.seeds if (kind, inp, k, s) in models] or [float("nan")]))
                if c["verdict"]:
                    useful[f"{kind} {inp} K={k}"] = {**k_useful(c["verdict"]["roc_auc"]["verdict"], c["verdict"]["pr_auc"]["verdict"], fprk, fpr1), "median_fpr_k": fprk, "median_fpr_k1": fpr1}
    return {"models": models, "training": training, "comparisons": comparisons, "useful": useful, "left_out": left_out, "missing": missing,
            "seconds": time.perf_counter() - t0, "n_records": len(val)}


def compare_inputs(scored, kind, k, seeds, config):
    """C against A of the same architecture, K and seed: the cycles of the two inputs differ a little, compare_pair uses the cycles of both."""
    rows = {}
    for i, seed in enumerate(seeds):
        if (kind, "c_v1", k, seed) in scored and (kind, "a", k, seed) in scored:
            try:
                rows[str(seed)] = compare_pair(scored[(kind, "c_v1", k, seed)], scored[(kind, "a", k, seed)], config.evaluation, seed_offset=i)
            except EvaluationError as exc:
                rows[str(seed)] = {"error": str(exc)}
    good = {k_: v for k_, v in rows.items() if "error" not in v}
    if not good:
        return {"seeds": rows, "verdict": None}
    return {"seeds": rows, "verdict": {m: seed_verdict([v[m] for v in good.values()], config.evaluation.seed_agreement) for m in ("roc_auc", "pr_auc")}}


def report(res, seeds):
    lines = [f"== Exp. 4 on {res['n_records']} MIT-BIH validation records (test split not opened); {len(seeds)} seeds; {res['seconds']:.0f} s"]
    for inp, d in res["left_out"].items():
        share = f"{100 * d['share_left_out']:.2f} %" if d["share_left_out"] is not None else "?"
        lines.append(f"   input {inp}: compared on {d['cycles_kept']} cycles that have a complete window of K={d['largest_k']} ({share} of the cycles of the K=1 models left out)")
    if res["missing"]:
        lines.append(f"   MODELS MISSING ({len(res['missing'])}): " + ", ".join(res["missing"][:6]) + (" ..." if len(res["missing"]) > 6 else ""))
    lines.append("-- models (mean over seeds, range in brackets); FPR, recall: percentile threshold from the other records")
    lines.append(f"   {'model':<26}{'ROC-AUC':>8}{'range':>16}{'PR-AUC':>8}{'recall':>8}{'FPR':>7}  seeds  epoch limit reached")
    groups = sorted({k[:3] for k in res["models"]}, key=lambda k: (k[1], k[0], k[2]))
    for g in groups:
        keys = [k for k in res["models"] if k[:3] == g]
        m = {name: spread([res["models"][k][name] for k in keys]) for name in ("roc_auc", "pr_auc", "recall", "fpr")}
        cap = sum(1 for k in keys if res["training"][k]["stopped_early"] is False)
        lines.append(f"   {g[0] + ' ' + g[1] + ' K=' + str(g[2]):<26}{m['roc_auc']['mean']:8.3f}{'(' + format(m['roc_auc']['min'], '.3f') + '-' + format(m['roc_auc']['max'], '.3f') + ')':>16}"
                     f"{m['pr_auc']['mean']:8.3f}{m['recall']['mean']:8.3f}{m['fpr']['mean']:7.3f}  {m['roc_auc']['n']:>5}  {cap} of {len(keys)}")
    lines.append("-- comparisons (a - b, per seed paired bootstrap over records; rule of TD-47: shown if the interval excludes 0 in >= 80 % of the seeds)")
    for name, c in res["comparisons"].items():
        v = c["verdict"]
        if v is None:
            lines.append(f"   {name}: no comparison (missing models or too few records)")
            continue
        any_row = next(r for r in c["seeds"].values() if "error" not in r)
        lo = [r["roc_auc"].get("low") for r in c["seeds"].values() if "roc_auc" in r and r["roc_auc"].get("low") is not None]
        hi = [r["roc_auc"].get("high") for r in c["seeds"].values() if "roc_auc" in r and r["roc_auc"].get("high") is not None]
        span = f"{min(lo):+.3f}..{max(hi):+.3f}" if lo else "none"
        r_, p_ = v["roc_auc"], v["pr_auc"]
        lines.append(f"   {name}\n      dROC-AUC {r_['mean_diff']:+.4f} (interval {span}) gain {r_['n_gain']}/{r_['n_seeds']} loss {r_['n_loss']}/{r_['n_seeds']} -> {r_['verdict']}; "
                     f"dPR-AUC {p_['mean_diff']:+.4f} gain {p_['n_gain']}/{p_['n_seeds']} loss {p_['n_loss']}/{p_['n_seeds']} -> {p_['verdict']}; common cycles {any_row['n_common']}")
    lines.append("-- is K > 1 useful? (gain shown for ROC-AUC and PR-AUC, and the median FPR not higher than at K=1)")
    for name, u in res["useful"].items():
        lines.append(f"   {name:<24} ROC gain {'yes' if u['roc_auc_gain_shown'] else 'no'}, PR gain {'yes' if u['pr_auc_gain_shown'] else 'no'}, FPR {u['median_fpr_k']:.3f} vs {u['median_fpr_k1']:.3f} at K=1 -> {'USEFUL' if u['useful'] else 'not shown to be useful'}")
    return "\n".join(lines)


def write_outputs(out, res, config, seeds):
    out.mkdir(parents=True, exist_ok=True)
    models = {"|".join(map(str, k)): {**v, "training": res["training"][k]} for k, v in res["models"].items()}
    data = {"step": "6.9", "split": "val", "experiment": "Exp. 4", "seeds": seeds, "agreement": config.evaluation.seed_agreement, "bootstrap_n": config.evaluation.bootstrap_n,
            "left_out": res["left_out"], "missing": res["missing"], "models": models, "comparisons": res["comparisons"], "useful": res["useful"]}
    (out / "results.json").write_text(json.dumps(clean(data), indent=1, ensure_ascii=False), encoding="utf-8")
    with (out / "models.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "input", "K", "seed", "n", "n_pathology", "roc_auc", "pr_auc", "recall", "fpr", "precision", "f1", "epochs_run", "best_epoch", "stopped_early", "train_seconds", "n_parameters"])
        for k, v in sorted(res["models"].items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2], kv[0][3])):
            t = res["training"][k]
            w.writerow([*k, v["n"], v["n_pathology"], v["roc_auc"], v["pr_auc"], v["recall"], v["fpr"], v["precision"], v["f1"], t["epochs_run"], t["best_epoch"], t["stopped_early"], t["train_seconds"], t["n_parameters"]])
    with (out / "comparisons.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "metric", "seed", "n_common", "a", "b", "diff", "low", "high"])
        for name, c in res["comparisons"].items():
            for seed, r in c["seeds"].items():
                if "error" in r:
                    continue
                for metric in ("roc_auc", "pr_auc"):
                    m = r[metric]
                    w.writerow([name, metric, seed, r["n_common"], m["a"], m["b"], m["diff"], m.get("low"), m.get("high")])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--sequence", default="models/sequence")
    parser.add_argument("--autoencoders", default="models/autoencoders")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--out", default="experiments/exp4")
    parser.add_argument("--report", default="reports/exp4_sequence_models.txt")
    parser.add_argument("--bootstrap-n", type=int, default=None, help="resamples of records per interval (default: configs\\evaluation.yaml, 2000); the number is saved in results.json")
    args = parser.parse_args()
    try:
        config = load_config()
        if args.bootstrap_n:
            config = replace(config, evaluation=replace(config.evaluation, bootstrap_n=args.bootstrap_n))
        if 1 not in args.ks:
            raise ModelError("--ks must include 1: K = 1 is the reference of the effect of K")
        res = run(args, config)
        text = report(res, args.seeds)
        print(text)
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text + "\n", encoding="utf-8")
        write_outputs(Path(args.out), res, config, args.seeds)
        print(f"written: {args.report}, {Path(args.out) / 'results.json'}, models.csv, comparisons.csv")
    except (ConfigError, DatasetError, ModelError, EvaluationError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
