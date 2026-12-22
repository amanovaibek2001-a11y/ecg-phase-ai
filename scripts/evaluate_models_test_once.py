"""The one evaluation of the frozen models on the TEST records of MIT-BIH (Phase 6, step 6.7; TD-53; R-04, SRS 20.1).

    python scripts\\evaluate_models_test_once.py

Run it ONCE, when nothing is going to be tuned any more. Nothing is selected on the test records: every configuration is reported (Dense and Conv, inputs A and
C V1, 5 seeds each, trained on MIT-BIH train; PCA and Isolation Forest for reference). The threshold of each model is the method of step 6.4 (--method, default pct)
calculated on ALL validation records of the branch and applied unchanged. The cycle sets of the test records are built here (build_cycle_sets does not offer
the test split) with the frozen pipeline, into --test-dir. Measured: ROC-AUC and PR-AUC with a bootstrap interval over records, recall, share of normal cycles
flagged, precision and F1 at the threshold, event metrics of step 6.2 (with intervals), the same under the label rule S2 (blocks as normal), the detection by the type of
the own beat (step 6.6b) and a table per record; label rule S0 (strict, TD-28) is the main one. The report goes to --report and the numbers to --out; after the
run a marker (time, SHA-256 of the configs, the protocol and every model file, the thresholds) is written to --marker. While it exists the script refuses to run again;
--force overrides this and is written into the new marker (`reruns`). A start that fails before the test records are evaluated writes nothing. No result is tuned, hidden or
replaced afterwards: the report is copied into the documents as it is, good or bad.
"""

import argparse
import contextlib
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_cycle_sets as build_script  # noqa: E402

from ecg_phase_ai.config import ConfigError, load_config  # noqa: E402
from ecg_phase_ai.datasets import DatasetError, load_protocol  # noqa: E402
from ecg_phase_ai.evaluation import (  # noqa: E402
    BEAT_NAMES,
    LABEL_FREE,
    EvaluationError,
    beat_type_rows,
    beat_verdict,
    bootstrap_by_record,
    bootstrap_event_summary,
    evaluate_record_events,
    method_threshold,
    operating_point,
    pr_auc,
    prevalence,
    relabel,
    roc_auc,
    score_record,
)
from ecg_phase_ai.models import ModelError, load_model_checked  # noqa: E402
from ecg_phase_ai.models.preliminary import load_sets  # noqa: E402
from ecg_phase_ai.preprocessing import PreprocessingError  # noqa: E402

SPLIT = "test"
NN_CONFIGS = (("dense_ae", "a"), ("dense_ae", "c_v1"), ("conv_ae", "a"), ("conv_ae", "c_v1"))
BASELINES = (("pca", "a"), ("pca", "c_v1"), ("iforest", "a"), ("iforest", "c_v1"))
SHOWN_TYPES = ("L", "R", "V", "A", "J", "nonblock")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def med(values):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return float(np.median(v)) if len(v) else float("nan")


def rng_text(values, fmt="{:.3f}"):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return "n/a"
    return fmt.format(np.median(v)) if len(v) == 1 or v.min() == v.max() else f"{fmt.format(np.median(v))} ({fmt.format(v.min())}-{fmt.format(v.max())})"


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


def model_list(args):
    """(family, input, seed, stem) of every model of the report; ModelError if one is missing (nothing of the test is touched before this check)."""
    wanted = [(f, i, seed, Path(args.autoencoders) / f"mitbih_{f}_{i}_s{seed}", ".pt") for f, i in NN_CONFIGS for seed in args.seeds]
    wanted += [(f, i, None, Path(args.baselines) / f"mitbih_{f}_{i}", ".joblib") for f, i in BASELINES]
    missing = [str(stem.with_suffix(suffix)) for _, _, _, stem, suffix in wanted if not stem.with_suffix(suffix).exists()]
    if missing:
        raise ModelError("missing models (nothing was evaluated): " + ", ".join(missing))
    return [(f, i, seed, stem) for f, i, seed, stem, _ in wanted]


def model_files(stem: Path):
    return [p for p in (stem.with_suffix(".pt"), stem.with_suffix(".joblib"), stem.with_suffix(".json")) if p.is_file()]


def evaluate_model(model, test_sets, threshold, config, args):
    """All the numbers of one model on the test records."""
    recs, sets = [], []
    for cs in test_sets:
        sr = score_record(model, cs)
        if sr is not None:
            recs.append(sr)
            sets.append(cs)
    if not recs:
        raise EvaluationError("the model can score no test cycle")
    th = {r.record: threshold for r in recs}
    out = {"records": [r.record for r in recs], "rules": {}}
    for rule in ("S0", "S2"):
        rel = [relabel(r, c, rule) for r, c in zip(recs, sets)]
        s, y = np.concatenate([r.scores for r in rel]), np.concatenate([r.label for r in rel])
        rid = np.concatenate([np.full(len(r.scores), r.record) for r in rel])
        row = {"prevalence": prevalence(rel), "roc_auc": roc_auc(s, y), "pr_auc": pr_auc(s, y)}
        for name, fn in (("roc_auc", roc_auc), ("pr_auc", pr_auc)):
            try:
                b = bootstrap_by_record(s, y, rid, fn, n_boot=args.bootstrap_n, confidence=config.evaluation.confidence, seed=config.evaluation.bootstrap_seed)
                row[f"{name}_low"], row[f"{name}_high"] = b.low, b.high
            except EvaluationError as exc:
                row[f"{name}_error"] = str(exc)
        op = operating_point(rel, th, args.method, config)
        row["operating_point"] = {k: op[k] for k in ("n", "n_pathology", "recall", "fpr", "precision", "f1")}
        row["events"] = op["events"]
        if rule == "S0":
            ev = [evaluate_record_events(r.record, r.label, r.r_s, r.rr_next_s, r.known_s, r.scores, threshold, config.evaluation) for r in rel]
            try:
                row["events_ci"] = bootstrap_event_summary(ev, config.evaluation)
            except EvaluationError as exc:
                row["events_ci_error"] = str(exc)
            per = []
            for r in rel:
                flagged, p, n = r.scores >= threshold, r.label == 1, r.label == 0
                per.append({"record": r.record, "n": len(r.label), "share_pathology": float(p.mean()), "recall": float(flagged[p].mean()) if p.any() else float("nan"),
                            "fpr": float(flagged[n].mean()) if n.any() else float("nan"),
                            "roc_auc": roc_auc(r.scores, r.label) if p.any() and n.any() else float("nan")})
            row["records"] = per
        out["rules"][rule] = row
    out["beat_types"] = beat_type_rows(recs, sets, th, args.types_bootstrap_n, config.evaluation.confidence, config.evaluation.bootstrap_seed)
    return out


def build_test_sets(args, protocol, config, workers):
    """Cycle sets of the test records, built with the frozen pipeline; returns the sets and the text the builder printed."""
    ids = protocol["splits"][SPLIT]
    buffer = io.StringIO()
    with ProcessPoolExecutor(max_workers=workers) as pool, contextlib.redirect_stdout(buffer):
        jobs = [("mitbih", Path(args.dir), rid, protocol["channel"], args.test_features, args.test_dir, args.reference_s, config) for rid in ids]
        results = list(pool.map(build_script.job, jobs))
        build_script.show(f"MIT-BIH test ({len(ids)} records)", results)
    return [cs for _, cs, _, _ in results if cs is not None], buffer.getvalue(), [name for name, cs, _, _ in results if cs is None]


def summarize(results):
    """Per configuration: medians and ranges over the seeds."""
    groups = {}
    for r in results:
        groups.setdefault((r["family"], r["input"]), []).append(r)
    return groups


def report_text(args, protocol, config, thresholds, val_ids, results, build_text, skipped):
    groups = summarize(results)
    lines = [f"TEST evaluation of the frozen models, {len(protocol['splits'][SPLIT])} records: {', '.join(protocol['splits'][SPLIT])}",
             f"threshold method {args.method} calculated on {len(val_ids)} validation records ({', '.join(val_ids)}) and applied unchanged; label rule S0 (strict, TD-28) is the main one",
             f"medians over the seeds with the range in parentheses; intervals are percentile bootstrap over records ({args.bootstrap_n} resamples)", ""]
    if skipped:
        lines.append(f"records without a cycle set: {', '.join(skipped)}\n")
    lines.append(build_text.rstrip())
    lines += ["", "== label rule S0 (strict): cycle metrics at the threshold",
              f"{'configuration':<18} {'models':>6} {'pathology':>9} {'ROC-AUC':>22} {'interval (median)':>19} {'PR-AUC':>22} {'recall':>22} {'share normal flagged':>24} {'F1':>22}"]
    for (family, inp), rows in groups.items():
        g = lambda f: [f(r["rules"]["S0"]) for r in rows]  # noqa: E731
        lines.append(f"{family + ' ' + inp:<18} {len(rows):6d} {rng_text(g(lambda x: x['prevalence']['share'])):>9} {rng_text(g(lambda x: x['roc_auc'])):>22} "
                     f"[{med(g(lambda x: x.get('roc_auc_low', float('nan')))):.3f}, {med(g(lambda x: x.get('roc_auc_high', float('nan')))):.3f}] {rng_text(g(lambda x: x['pr_auc'])):>22} "
                     f"{rng_text(g(lambda x: x['operating_point']['recall'])):>22} {rng_text(g(lambda x: x['operating_point']['fpr'])):>24} {rng_text(g(lambda x: x['operating_point']['f1'])):>22}")
    lines += ["", "== events (step 6.2), label rule S0; records with more than half pathology are left out of the sums",
              f"{'configuration':<18} {'sensitivity':>22} {'interval':>17} {'false alarms/h':>22} {'interval':>17} {'median latency, s':>22}"]
    for (family, inp), rows in groups.items():
        g = lambda f: [f(r["rules"]["S0"]["events"]) for r in rows]  # noqa: E731
        lo = lambda k, i: med([r["rules"]["S0"]["events_ci"][k][i] if "events_ci" in r["rules"]["S0"] else float("nan") for r in rows])  # noqa: E731
        lines.append(f"{family + ' ' + inp:<18} {rng_text(g(lambda x: x['sensitivity'])):>22} [{lo('sensitivity_ci', 0):.2f}, {lo('sensitivity_ci', 1):.2f}] "
                     f"{rng_text(g(lambda x: x['false_alarms_per_hour']), '{:.1f}'):>22} [{lo('false_alarms_per_hour_ci', 0):.1f}, {lo('false_alarms_per_hour_ci', 1):.1f}] {rng_text(g(lambda x: x['latency_median_s']), '{:.2f}'):>22}")
    first = next(iter(groups.values()))[0]["rules"]["S0"]["events"]
    lines.append(f"records left out as continuous pathology: {', '.join(first['continuous_records']) or '-'}")
    lines += ["", "== label rule S2 (blocks L, R count as normal; secondary, step 6.6)",
              f"{'configuration':<18} {'pathology':>9} {'ROC-AUC':>22} {'PR-AUC':>22} {'recall':>22} {'share normal flagged':>24}"]
    for (family, inp), rows in groups.items():
        g = lambda f: [f(r["rules"]["S2"]) for r in rows]  # noqa: E731
        lines.append(f"{family + ' ' + inp:<18} {rng_text(g(lambda x: x['prevalence']['share'])):>9} {rng_text(g(lambda x: x['roc_auc'])):>22} {rng_text(g(lambda x: x['pr_auc'])):>22} "
                     f"{rng_text(g(lambda x: x['operating_point']['recall'])):>22} {rng_text(g(lambda x: x['operating_point']['fpr'])):>24}")
    lines += ["", "== detection by the type of the own beat (step 6.6b); AUC against strict-normal cycles with an own N beat; rule: >= 30 cycles, AUC >= 0.90, share flagged >= 0.5"]
    for (family, inp), rows in groups.items():
        ref = rows[0]["beat_types"]["reference"]
        lines.append(f"-- {family} {inp}: reference n={ref['n']}, share flagged {rng_text([r['beat_types']['reference']['flagged'] for r in rows])}")
        lines.append(f"   {'type':<9} {'name':<28} {'n':>6} {'records':>8} {'share flagged':>22} {'AUC':>22}  verdict")
        for g_ in SHOWN_TYPES:
            have = [r["beat_types"]["types"][g_] for r in rows if g_ in r["beat_types"]["types"]]
            if not have:
                lines.append(f"   {g_:<9} {BEAT_NAMES.get(g_, ''):<28} {0:6d}")
                continue
            n, fl, au = int(med([h["n"] for h in have])), med([h["flagged"] for h in have]), med([h["roc_auc"] for h in have])
            lines.append(f"   {g_:<9} {BEAT_NAMES.get(g_, ''):<28} {n:6d} {int(med([h['n_records'] for h in have])):8d} {rng_text([h['flagged'] for h in have]):>22} {rng_text([h['roc_auc'] for h in have]):>22}  {beat_verdict(n, au, fl)}")
    nn = [r for r in results if r["family"] in ("dense_ae", "conv_ae")]
    lines += ["", f"== per record, label rule S0, median over the {len(nn)} autoencoders",
              f"{'record':<12} {'cycles':>7} {'pathology':>9} {'recall':>8} {'share normal flagged':>22} {'ROC-AUC':>8}"]
    for rec in nn[0]["rules"]["S0"]["records"]:
        name = rec["record"]
        rows = [p for r in nn for p in r["rules"]["S0"]["records"] if p["record"] == name]
        lines.append(f"{name:<12} {rows[0]['n']:7d} {med([p['share_pathology'] for p in rows]):9.3f} {med([p['recall'] for p in rows]):8.3f} {med([p['fpr'] for p in rows]):22.3f} {med([p['roc_auc'] for p in rows]):8.3f}")
    lines += ["", "thresholds (from validation):"]
    for (family, inp), rows in groups.items():
        lines.append(f"   {family + ' ' + inp:<18} " + ", ".join(f"{r['threshold']:.4f}" for r in rows))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets", help="cycle sets of the VALIDATION records (the thresholds)")
    parser.add_argument("--test-dir", default="data/processed/test_cycle_sets", help="where the cycle sets of the test records are written")
    parser.add_argument("--test-features", default="data/processed/test_phase_features")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--baselines", default="models/baselines")
    parser.add_argument("--autoencoders", default="models/autoencoders")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--method", default="pct", choices=list(LABEL_FREE))
    parser.add_argument("--reference-s", type=float, default=15.0)
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--types-bootstrap-n", type=int, default=300)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", default="reports/models_test_evaluation.txt")
    parser.add_argument("--out", default="experiments/test_models")
    parser.add_argument("--marker", default="data/metadata/models_test_evaluation_done.json")
    parser.add_argument("--force", action="store_true", help="run again although the test split has already been used for the models (recorded)")
    args = parser.parse_args()
    marker, report_path, out_dir = Path(args.marker), Path(args.report), Path(args.out)
    reruns = []
    if marker.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if not args.force:
            print(f"refused: the test split was already evaluated for the models on {previous.get('time')} ({marker}); the result is in {report_path}.\n"
                  "A second run would turn it into a validation split. Use --force only if you accept that, it is written to the marker.", file=sys.stderr)
            return 2
        reruns = previous.get("reruns", []) + [previous.get("time")]
    try:
        config = load_config()
        config = replace(config, evaluation=replace(config.evaluation, bootstrap_n=args.bootstrap_n))
        protocol = load_protocol(args.protocol)
        if not protocol["splits"].get(SPLIT):
            raise DatasetError("the protocol has no test records")
        models = model_list(args)  # every model must exist before the test records are touched
        val_ids = [f"mitbih_{r}" for r in protocol["splits"]["val"]]
        val_sets = load_sets(args.cycles, val_ids)
        loaded = []
        thresholds = {}
        for family, inp, seed, stem in models:
            model = load_model_checked(stem, config)
            val_recs = [r for r in (score_record(model, cs) for cs in val_sets) if r is not None]
            thresholds[stem.name] = method_threshold(args.method, val_recs, config.thresholds)
            loaded.append((family, inp, seed, stem, model))
        fingerprint = {"configs": {p.name: sha256(p) for p in sorted(Path(args.config_dir).glob("*.yaml"))}, "protocol": sha256(Path(args.protocol)),
                       "models": {p.name: sha256(p) for _, _, _, stem, _ in loaded for p in model_files(stem)}}
        test_sets, build_text, skipped = build_test_sets(args, protocol, config, args.workers)
        if not test_sets:
            raise DatasetError("no cycle set could be built for the test records")
        results = []
        for family, inp, seed, stem, model in loaded:
            print(f"   [{datetime.now().strftime('%H:%M:%S')}] {stem.name} ...", file=sys.stderr, flush=True)
            results.append({"family": family, "input": inp, "seed": seed, "model": stem.name, "threshold": thresholds[stem.name], **evaluate_model(model, test_sets, thresholds[stem.name], config, args)})
        text = report_text(args, protocol, config, thresholds, [v.removeprefix("mitbih_") for v in val_ids], results, build_text, skipped)
    except (ConfigError, DatasetError, ModelError, EvaluationError, PreprocessingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1  # nothing is written: the test split has not been used up by a failed start
    print(text)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(clean({"step": "6.7", "split": SPLIT, "method": args.method, "seeds": args.seeds, "models": results}), indent=1, ensure_ascii=False), encoding="utf-8")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "records": protocol["splits"][SPLIT], "method": args.method,
                                   "thresholds": thresholds, "reruns": reruns, **fingerprint}, indent=1), encoding="utf-8")
    print(f"saved: {report_path}, {out_dir / 'results.json'}; marker: {marker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
