"""Exp. 6, robustness to noise (Phase 6, step 6.10; TD-56). VALIDATION records of MIT-BIH only; the test split is not read (R-04).

    python -u scripts\\evaluate_noise_robustness.py | Tee-Object -FilePath reports\\exp6_noise_console.txt

Synthetic noise (baseline drift, muscle noise, mains 60 Hz; evaluation/noise.py) is added to the RAW record at SNR 24, 18, 12 and 6 dB (`--levels`), and the whole frozen
pipeline (filters, R peaks, cycles, phase features) is run again on it; the cycle sets go to `--noise-dir` (an existing set is reused, `--rebuild` makes them again). The
trained models are not changed and the thresholds are NOT recalculated: each model keeps its threshold of the method of step 6.4 (`--method`, default pct) calculated on
the CLEAN validation records, as a device would have it. Measured per model and condition: ROC-AUC and PR-AUC with the drop against the clean record (interval by record, TD-56;
a drop is "shown" by the rule of TD-47: the interval is below 0 in at least 80 % of the seeds), recall and the share of normal cycles flagged at the fixed threshold, the number
of cycles the detector makes, and, for Dense and Conv, input C (V1) against input A in the same noise (paired by cycle, rule of TD-47). Nothing is tuned on the result.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ecg_phase_ai.config import ConfigError, load_config  # noqa: E402
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol  # noqa: E402
from ecg_phase_ai.evaluation import (  # noqa: E402
    LABEL_FREE,
    NOISE_KINDS,
    DropBootstrap,
    EvaluationError,
    NoiseError,
    add_noise,
    compare_pair,
    conditions,
    method_threshold,
    pr_auc,
    roc_auc,
    score_record,
    seed_verdict,
)
from ecg_phase_ai.features import CycleSetError, build_cycle_set, load_cycle_set, mitbih_labeler, save_cycle_set  # noqa: E402
from ecg_phase_ai.models import ModelError, load_model_checked  # noqa: E402
from ecg_phase_ai.phase import PhaseError  # noqa: E402
from ecg_phase_ai.pipeline import extract_record_features  # noqa: E402
from ecg_phase_ai.preprocessing import PreprocessingError  # noqa: E402

NN = (("dense_ae", "a"), ("dense_ae", "c_v1"), ("conv_ae", "a"), ("conv_ae", "c_v1"))
BASE = (("pca", "a"), ("pca", "c_v1"))
METRICS = {"roc_auc": roc_auc, "pr_auc": pr_auc}
AGREEMENT = 0.8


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


def job(a):
    """Cycle set of one record in one noise condition."""
    directory, rid, channel, kind, snr, out, reference_s, noise_seed, config, rebuild = a
    target = Path(out)
    if not rebuild and (target / f"mitbih_{rid}_cycles.npz").is_file():
        return rid, True, None
    try:
        rec = load_mitbih_record(directory, rid, channel)
        noisy = add_noise(rec.signal, rec.fs, kind, snr, rid, noise_seed)
        table, meta = extract_record_features(config, rec.fs, noisy, reference_s=reference_s)
        cs = build_cycle_set(config, f"mitbih_{rid}", "mitbih", rec.fs, noisy, table, meta, labeler=mitbih_labeler(rec, rec.fs))
        save_cycle_set(target, cs, config)
    except (PreprocessingError, PhaseError, CycleSetError, NoiseError) as exc:
        return rid, False, str(exc)
    return rid, False, None


def build_conditions(args, protocol, config, conds, val_ids):
    sets, problems = {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for c in conds:
            out = Path(args.noise_dir) / c.name
            jobs = [(args.dir, rid, protocol["channel"], c.kind, c.snr_db, str(out), args.reference_s, args.noise_seed, config, args.rebuild) for rid in val_ids]
            res = list(pool.map(job, jobs))
            for rid, reused, err in res:
                if err:
                    problems.append(f"{c.name} {rid}: {err}")
            print(f"   [{datetime.now().strftime('%H:%M:%S')}] cycle sets {c.name}: {sum(1 for _, _, e in res if not e)}/{len(res)} records"
                  f"{' (reused)' if res and all(r for _, r, e in res if not e) else ''}", file=sys.stderr, flush=True)
            sets[c.name] = [load_cycle_set(out, f"mitbih_{rid}") for rid, _, e in res if not e]
    return sets, problems


def pooled(recs):
    return (np.concatenate([r.scores for r in recs]), np.concatenate([r.label for r in recs]), np.concatenate([np.full(len(r.scores), r.record) for r in recs]))


def at_threshold(s, y, th):
    flagged = s >= th
    return {"n": int(len(y)), "n_pathology": int(y.sum()), "recall": float(flagged[y == 1].mean()) if y.any() else float("nan"),
            "fpr": float(flagged[y == 0].mean()) if (y == 0).any() else float("nan")}


def cycle_counts(sets):
    n = sum(len(cs.index) for cs in sets)
    labelled = sum(int(np.isin(cs.label, (0, 1)).sum()) for cs in sets)
    path = sum(int((cs.label == 1).sum()) for cs in sets)
    return {"cycles": n, "labelled_cycles": labelled, "pathology_cycles": path}


def stem_of(family, inp, seed, args):
    if seed is None:
        return Path(args.baselines) / f"mitbih_{family}_{inp}"
    return Path(args.autoencoders) / f"mitbih_{family}_{inp}_s{seed}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets", help="clean cycle sets of the validation records")
    parser.add_argument("--noise-dir", default="data/processed/noise_cycle_sets")
    parser.add_argument("--baselines", default="models/baselines")
    parser.add_argument("--autoencoders", default="models/autoencoders")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--kinds", nargs="+", default=list(NOISE_KINDS), choices=list(NOISE_KINDS))
    parser.add_argument("--levels", nargs="+", type=float, default=[24, 18, 12, 6], help="SNR in dB")
    parser.add_argument("--method", default="pct", choices=list(LABEL_FREE))
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--reference-s", type=float, default=15.0)
    parser.add_argument("--bootstrap-n", type=int, default=300)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--report", default="reports/exp6_noise_robustness.txt")
    parser.add_argument("--out", default="experiments/exp6")
    args = parser.parse_args()
    t0 = datetime.now()
    try:
        config = load_config()
        config = replace(config, evaluation=replace(config.evaluation, bootstrap_n=args.bootstrap_n))
        protocol = load_protocol(args.protocol)
        val_ids = list(protocol["splits"]["val"])
        wanted = [(f, i, s) for f, i in NN for s in args.seeds] + [(f, i, None) for f, i in BASE]
        missing = [str(stem_of(*w, args).with_suffix(".pt" if w[2] is not None else ".joblib")) for w in wanted
                   if not stem_of(*w, args).with_suffix(".pt" if w[2] is not None else ".joblib").exists()]
        if missing:
            raise ModelError("missing models (nothing was evaluated): " + ", ".join(missing))
        clean_sets = [load_cycle_set(args.cycles, f"mitbih_{r}") for r in val_ids]
        conds = conditions(args.kinds, args.levels)
        noisy_sets, problems = build_conditions(args, protocol, config, conds, val_ids)

        results, scored, thresholds = {}, {}, {}
        for family, inp, seed in wanted:
            stem = stem_of(family, inp, seed, args)
            model = load_model_checked(stem, config)
            base_recs = [r for r in (score_record(model, cs) for cs in clean_sets) if r is not None]
            th = method_threshold(args.method, base_recs, config.thresholds)
            thresholds[stem.name] = th
            s0, y0, r0 = pooled(base_recs)
            ids = [r.record for r in base_recs]
            boot = None
            if seed is not None:
                try:
                    boot = DropBootstrap(s0, y0, r0, config.evaluation.bootstrap_n, config.evaluation.confidence, config.evaluation.bootstrap_seed, ids)
                except EvaluationError as exc:
                    if f"no intervals: {exc}" not in problems:
                        problems.append(f"no intervals: {exc}")
            row = {"family": family, "input": inp, "seed": seed, "threshold": th,
                   "clean": {"roc_auc": roc_auc(s0, y0), "pr_auc": pr_auc(s0, y0), **at_threshold(s0, y0, th)}}
            scored[(family, inp, seed, "clean")] = base_recs
            for c in conds:
                recs = [r for r in (score_record(model, cs) for cs in noisy_sets[c.name]) if r is not None]
                if not recs:
                    row[c.name] = {"error": "the model scored no labelled cycle"}
                    continue
                s, y, r = pooled(recs)
                cell = {"roc_auc": roc_auc(s, y), "pr_auc": pr_auc(s, y), **at_threshold(s, y, th)}
                if boot is not None:
                    for name, fn in METRICS.items():
                        try:
                            cell[f"{name}_drop"] = boot.difference(s, y, r, fn, name)
                        except EvaluationError as exc:
                            cell[f"{name}_drop"] = {"diff": cell[name] - row["clean"][name], "error": str(exc)}
                row[c.name] = cell
                scored[(family, inp, seed, c.name)] = recs
            results[stem.name] = row
            print(f"   [{datetime.now().strftime('%H:%M:%S')}] {stem.name} done", file=sys.stderr, flush=True)

        # verdicts: the drop (rule of TD-47 over the seeds) and input C against A in the same condition
        verdicts = {}
        for family, inp in NN:
            for c in conds:
                rows = {m: [results[stem_of(family, inp, s, args).name][c.name].get(f"{m}_drop", {}) for s in args.seeds] for m in METRICS}
                verdicts[f"{family}|{inp}|{c.name}|drop"] = {m: seed_verdict([x for x in rows[m] if "diff" in x], AGREEMENT) for m in METRICS if any("diff" in x for x in rows[m])}
        compare = {}
        for family in ("dense_ae", "conv_ae"):
            for name in ["clean"] + [c.name for c in conds]:
                per = []
                for k, s in enumerate(args.seeds):
                    a, cc = scored.get((family, "a", s, name)), scored.get((family, "c_v1", s, name))
                    if a and cc:
                        per.append(compare_pair(cc, a, config.evaluation, seed_offset=k))
                if per:
                    compare[f"{family}|{name}"] = {"seeds": per, "verdict": {m: seed_verdict([p[m] for p in per], AGREEMENT) for m in METRICS}}
        counts = {"clean": cycle_counts(clean_sets), **{c.name: cycle_counts(noisy_sets[c.name]) for c in conds}}
    except (ConfigError, DatasetError, ModelError, EvaluationError, PreprocessingError, NoiseError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = report_text(args, conds, val_ids, results, verdicts, compare, counts, problems, thresholds, (datetime.now() - t0).total_seconds())
    print(text)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(text, encoding="utf-8")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "results.json").write_text(json.dumps(clean({
        "step": "6.10", "split": "val", "experiment": "Exp. 6", "method": args.method, "seeds": args.seeds, "levels_db": args.levels, "kinds": args.kinds, "models": results,
        "cycle_counts": counts, "drop_verdicts": verdicts, "c_against_a": compare, "problems": problems}), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written: {args.report}, {Path(args.out) / 'results.json'}")
    return 0


def mean_over(results, family, inp, seeds, cond, key):
    v = [results[f"mitbih_{family}_{inp}_s{s}"][cond][key] for s in seeds if key in results[f"mitbih_{family}_{inp}_s{s}"].get(cond, {})]
    return float(np.mean(v)) if v else float("nan")


def report_text(args, conds, val_ids, results, verdicts, compare, counts, problems, thresholds, seconds):
    L = [f"== Exp. 6: robustness to synthetic noise on MIT-BIH validation records ({len(val_ids)}; test split not opened); {len(args.seeds)} seeds; {seconds:.0f} s",
         f"   noise added to the raw record before the frozen pipeline; SNR against the variance of the record as given; seed of the noise {args.noise_seed} (one realisation per record and kind)",
         f"   thresholds: method {args.method} on the CLEAN validation records, NOT recalculated in noise; drop = noisy - clean, shown by the rule of TD-47 ({int(AGREEMENT * 100)} % of seeds, bootstrap by record {args.bootstrap_n})"]
    L += [f"   problem: {p}" for p in problems]
    L += ["", "-- cycles built by the detector (all records)", "   condition            cycles  labelled  pathology"]
    for k, v in counts.items():
        L.append(f"   {k:<20} {v['cycles']:>7} {v['labelled_cycles']:>9} {v['pathology_cycles']:>10}")
    names = ["clean"] + [c.name for c in conds]
    for family, inp in NN + BASE:
        seeds = args.seeds if family != "pca" else [None]
        L += ["", f"-- {family} {inp}: mean over {len(seeds)} seed(s); recall / share of normal flagged at the clean threshold"]
        L.append("   condition              ROC-AUC   PR-AUC  recall  flagged   drop ROC-AUC (verdict)        drop PR-AUC (verdict)")
        for n in names:
            vals = {}
            for key in ("roc_auc", "pr_auc", "recall", "fpr"):
                v = [results[k][n][key] for k in results if results[k]["family"] == family and results[k]["input"] == inp and key in results[k].get(n, {})]
                vals[key] = float(np.mean(v)) if v else float("nan")
            d = ""
            ver = verdicts.get(f"{family}|{inp}|{n}|drop")
            if ver:
                for m in ("roc_auc", "pr_auc"):
                    x = ver.get(m)
                    d += f"   {x['mean_diff']:+.3f} ({x['verdict']}, {x['n_loss']}/{x['n_seeds']})".ljust(32) if x else " " * 32
            L.append(f"   {n:<20} {vals['roc_auc']:>9.3f} {vals['pr_auc']:>8.3f} {vals['recall']:>7.3f} {vals['fpr']:>8.3f}{d}")
    L += ["", "-- input C (V1) against input A in the same condition (C - A, paired by cycle; rule of TD-47: gain = C better)"]
    for fam in ("dense_ae", "conv_ae"):
        L.append(f"   {fam}   condition             ROC-AUC diff (verdict)             PR-AUC diff (verdict)")
        for n in names:
            c = compare.get(f"{fam}|{n}")
            if not c:
                continue
            x, y = c["verdict"]["roc_auc"], c["verdict"]["pr_auc"]
            L.append(f"      {n:<22} {x['mean_diff']:+.3f} ({x['verdict']}, gain {x['n_gain']}/loss {x['n_loss']} of {x['n_seeds']})".ljust(80) + f" {y['mean_diff']:+.3f} ({y['verdict']})")
    L += ["", "thresholds (clean validation): " + ", ".join(f"{k} {v:.4f}" for k, v in thresholds.items())]
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
