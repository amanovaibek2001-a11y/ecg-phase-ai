"""Compare detector variants (R position, confirmation window, threshold) on the TRAIN records (step 3.5; tuning only on train, R-04).

    python scripts\\sweep_rpeak_localization.py
    python scripts\\sweep_rpeak_localization.py --synthetic data\\generated\\quality_eval   # also a check on synthetic train
    python scripts\\sweep_rpeak_localization.py --workers 4
    python scripts\\sweep_rpeak_localization.py --variants second --synthetic data\\generated\\quality_eval   # second sweep: thresholds

Every variant is the detector with some parameters of configs/rpeak.yaml replaced (the file itself is not changed);
the variants state all tuned parameters explicitly, so they do not depend on the defaults of the file.
The first sweep found that localization 'energy' with refine_window_s 0.08 is the best way to place R; this sweep builds on it.
For every variant it prints, over all MIT-BIH train records, Se and PPV with the tolerance 50 ms (strict) and
150 ms (the tolerance of the standard ANSI/AAMI EC57), the position error and the records with most errors.
With --synthetic it also prints the result on the synthetic train split, so that a change which helps real records
does not silently break the synthetic ones. Val and test records are not read by this script.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.cycle_analysis import RPeakDetector, match_beats
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol

END_MARGIN_S = 0.5
BASE = {"localization": "energy", "refine_window_s": 0.08, "threshold_factor": 0.25}  # the values before the second sweep
VARIANTS = {
    "A energy r=0.08 (best of the first sweep)": dict(BASE),
    "B energy r=0.10": {**BASE, "refine_window_s": 0.10},
    "C energy r=0.12": {**BASE, "refine_window_s": 0.12},
    "D A + confirm 0.10 s": {**BASE, "confirm_window_s": 0.10},
    "E A + confirm 0.15 s": {**BASE, "confirm_window_s": 0.15},
    "F A + confirm 0.20 s": {**BASE, "confirm_window_s": 0.20},
    "G A + threshold 0.35": {**BASE, "threshold_factor": 0.35},
    "H A + threshold 0.50": {**BASE, "threshold_factor": 0.50},
    "I E + threshold 0.35": {**BASE, "confirm_window_s": 0.15, "threshold_factor": 0.35},
}

# Second sweep: localization radius 0.10 (first sweep: radii 0.08-0.12 are equal) with different thresholds.
BASE2 = {"localization": "energy", "refine_window_s": 0.10, "threshold_factor": 0.25}
VARIANTS_SECOND = {
    "J r=0.10 + threshold 0.25 (before the sweep)": dict(BASE2),
    "K r=0.10 + threshold 0.30": {**BASE2, "threshold_factor": 0.30},
    "L r=0.10 + threshold 0.35": {**BASE2, "threshold_factor": 0.35},
    "M r=0.10 + threshold 0.40": {**BASE2, "threshold_factor": 0.40},
    "N r=0.10 + threshold 0.35 + confirm 0.10 s": {**BASE2, "threshold_factor": 0.35, "confirm_window_s": 0.10},
}


def detect(rpeak_config, signal, fs):
    """(sample, decision sample) of the detected beats, sorted by sample."""
    beats = RPeakDetector(rpeak_config, fs).process(signal)
    order = np.argsort([b.sample for b in beats], kind="stable")
    return (np.array([beats[i].sample for i in order], dtype=int), np.array([beats[i].detected_at for i in order], dtype=int))


def counts(truth, found, detected_at, tolerances, limit):
    keep = found < limit
    truth, found, detected_at = truth[truth < limit], found[keep], detected_at[keep]
    out, errors, latencies = {}, [], []
    for tol in tolerances:
        pairs, missed, extra = match_beats(truth, found, tol)
        out[tol] = (len(pairs), len(missed), len(extra))
        if tol == tolerances[-1]:  # position error and latency of the pairs found with the widest tolerance
            errors = [(found[j] - truth[i]) for i, j in pairs]
            latencies = [(detected_at[j] - truth[i]) for i, j in pairs]
    return out, errors, latencies


def eval_mitbih(job):
    directory, rid, channel, rpeak_config = job
    rec = load_mitbih_record(directory, rid, channel)
    fs = rec.fs
    tolerances = [int(round(0.05 * fs)), int(round(0.15 * fs))]
    order = np.argsort(rec.beat_samples)
    found, detected_at = detect(rpeak_config, rec.signal, fs)
    result, errors, latencies = counts(rec.beat_samples[order], found, detected_at, tolerances, rec.n_samples - int(END_MARGIN_S * fs))
    return rid, fs, tolerances, result, np.array(errors) / fs * 1000.0, np.array(latencies) / fs * 1000.0


def eval_synthetic(job):
    directory, rid, rpeak_config = job
    from ecg_phase_ai.datasets import load_record

    rec = load_record(directory, rid)
    fs = float(rec.fs)
    signal = np.asarray(rec.signal, dtype=float)
    truth = np.asarray(rec.r_samples, dtype=int)
    truth = truth[(truth >= 0) & (truth < len(signal))]
    hidden = rec.labels.anomaly_type[truth] == 104  # beats hidden by a dropout cannot be seen
    kind = rec.labels.anomaly_type[truth]
    found, _ = detect(rpeak_config, signal, fs)
    limit = len(signal) - int(END_MARGIN_S * fs)
    tol = int(round(0.05 * fs))
    keep = ~hidden & (truth < limit)
    pairs, missed, extra = match_beats(truth[keep], np.sort(found[found < limit]), tol)
    kept_kind = kind[keep]
    hit = np.zeros(keep.sum(), dtype=bool)
    hit[[i for i, _ in pairs]] = True
    special = {name: (int(hit[kept_kind == code].sum()), int((kept_kind == code).sum())) for name, code in (("premature_beat", 2), ("qrs_morphology", 4))}
    return len(pairs), len(missed), len(extra), special


def rates(tp, fn, fp):
    return 100.0 * tp / max(tp + fn, 1), 100.0 * tp / max(tp + fp, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--synthetic", default=None, help="synthetic dataset directory (its train split is used)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--variants", choices=("first", "second"), default="first", help="which set of variants to compare")
    args = parser.parse_args()
    try:
        config = load_config()
        protocol = load_protocol(args.protocol)
        train = protocol["splits"]["train"]
        synthetic_ids = []
        if args.synthetic:
            from ecg_phase_ai.datasets import load_splits

            synthetic_ids = load_splits(args.synthetic)["train"]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for name, overrides in (VARIANTS if args.variants == "first" else VARIANTS_SECOND).items():
                rpeak = replace(config.rpeak, **overrides)
                rows = list(pool.map(eval_mitbih, [(Path(args.dir), rid, protocol["channel"], rpeak) for rid in train]))
                print(f"== {name}   (MIT-BIH train, {len(rows)} records)", flush=True)
                total = {}
                for tol_index, label in ((0, "50 ms"), (1, "150 ms")):
                    tp = fn = fp = 0
                    for _, _, tols, res, *_ in rows:
                        a, b, c = res[tols[tol_index]]
                        tp, fn, fp = tp + a, fn + b, fp + c
                    se, ppv = rates(tp, fn, fp)
                    total[label] = (tp, fn, fp)
                    print(f"   tolerance {label:>6}: TP {tp} FN {fn} FP {fp}   Se {se:.2f} %   PPV {ppv:.2f} %")
                errors = np.concatenate([r[4] for r in rows])
                latencies = np.concatenate([r[5] for r in rows])
                if len(errors):
                    print(f"   position error of beats matched at 150 ms, ms: median {np.median(errors):+.0f}, 95% of |error| below {np.percentile(np.abs(errors), 95):.0f}; "
                          f"latency, ms: median {np.median(latencies):.0f}, 95% {np.percentile(latencies, 95):.0f}")
                worst = sorted(rows, key=lambda r: -(r[3][r[2][0]][1] + r[3][r[2][0]][2]))[:6]
                print("   most errors at 50 ms: " + "; ".join(f"{r[0]}: FN {r[3][r[2][0]][1]} FP {r[3][r[2][0]][2]}" for r in worst))
                if synthetic_ids:
                    syn = list(pool.map(eval_synthetic, [(args.synthetic, rid, rpeak) for rid in synthetic_ids]))
                    tp, fn, fp = (sum(r[i] for r in syn) for i in range(3))
                    se, ppv = rates(tp, fn, fp)
                    special = {k: (sum(r[3][k][0] for r in syn), sum(r[3][k][1] for r in syn)) for k in ("premature_beat", "qrs_morphology")}
                    print(f"   synthetic train, 50 ms: Se {se:.2f} %  PPV {ppv:.2f} %; "
                          + "; ".join(f"{k} {a}/{b}" for k, (a, b) in special.items()))
    except (ConfigError, DatasetError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
