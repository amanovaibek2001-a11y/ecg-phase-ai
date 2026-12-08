"""Compare the R-peak detector with the MIT-BIH annotations (step 3.5).

    python scripts\\evaluate_rpeaks_mitbih.py                       # train and val records of the protocol
    python scripts\\evaluate_rpeaks_mitbih.py --splits val --records 100 101
    python scripts\\evaluate_rpeaks_mitbih.py --no-reference        # skip the wfdb reference (faster)

True beats are the beat annotations (TD-28) of the MLII channel. Our streaming detector (parameters from
configs/rpeak.yaml, tuned on synthetic data) is compared with the offline `wfdb.processing.xqrs_detect`, which is
NOT causal and is used only as a reference. A detection matches a beat within the tolerance (default 50 ms),
one to one. True beats in the last 0.5 s of a record are left out (and detections there). Parameters may be tuned
only on the TRAIN records; the test split is to be used once (R-04). Results are measured, not expected.
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.cycle_analysis import RPeakDetector, match_beats
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol
from ecg_phase_ai.preprocessing import PreprocessingError

END_MARGIN_S = 0.5
NEAR_NOISE_S = 5.0  # a miss or false detection within this time of a noise mark is counted as "near noise"


def run_ours(config, signal, fs):
    beats = RPeakDetector(config.rpeak, fs).process(signal)
    return (np.array([b.sample for b in beats], dtype=int), np.array([b.detected_at for b in beats], dtype=int))


def run_reference(signal, fs):
    from wfdb import processing

    return np.sort(np.asarray(processing.xqrs_detect(sig=signal, fs=fs, verbose=False), dtype=int))


def score(truth, found, tolerance, limit):
    """TP, FN, FP and the indices needed for breakdowns; beats at or after `limit` are left out."""
    truth_idx = np.flatnonzero(truth < limit)
    found_keep = np.flatnonzero(found < limit)
    pairs, missed, extra = match_beats(truth[truth_idx], found[found_keep], tolerance)
    return pairs, truth_idx, found_keep, [truth_idx[k] for k in missed], [found_keep[k] for k in extra]


def near(samples, marks, distance):
    if len(marks) == 0 or len(samples) == 0:
        return np.zeros(len(samples), dtype=bool)
    nearest = np.abs(np.asarray(samples)[:, None] - marks[None, :]).min(axis=1)
    return nearest <= distance


def evaluate(directory, protocol, split, config, tolerance_ms, records, with_reference):
    ids = records or protocol["splits"][split]
    per_record, symbol_hits = [], defaultdict(lambda: np.zeros(2, dtype=int))  # symbol -> [TP, FN] (ours)
    errors, latencies = [], []
    totals = {"ours": np.zeros(3, dtype=int), "ref": np.zeros(3, dtype=int)}
    near_counts = np.zeros(4, dtype=int)  # ours: FN near noise, FN elsewhere, FP near noise, FP elsewhere
    for rid in ids:
        rec = load_mitbih_record(directory, rid, protocol["channel"])
        fs = rec.fs
        tol = int(round(tolerance_ms / 1000.0 * fs))
        limit = rec.n_samples - int(END_MARGIN_S * fs)
        order = np.argsort(rec.beat_samples)
        truth, symbols = rec.beat_samples[order], rec.beat_symbols[order]
        found, detected_at = run_ours(config, rec.signal, fs)
        pairs, truth_idx, found_keep, missed, extra = score(truth, found, tol, limit)
        tp, fn, fp = len(pairs), len(missed), len(extra)
        totals["ours"] += [tp, fn, fp]
        for i, j in pairs:
            symbol_hits[symbols[truth_idx[i]]][0] += 1
            errors.append((found[found_keep[j]] - truth[truth_idx[i]]) / fs * 1000.0)
            latencies.append((detected_at[found_keep[j]] - truth[truth_idx[i]]) / fs * 1000.0)
        for k in missed:
            symbol_hits[symbols[k]][1] += 1
        d = NEAR_NOISE_S * fs
        n_fn = int(near(truth[missed], rec.noise_samples, d).sum()) if missed else 0
        n_fp = int(near(found[extra], rec.noise_samples, d).sum()) if extra else 0
        near_counts += [n_fn, fn - n_fn, n_fp, fp - n_fp]
        row = {"record": rid, "beats": tp + fn, "tp": tp, "fn": fn, "fp": fp, "noise_marks": len(rec.noise_samples)}
        if with_reference:
            ref = run_reference(rec.signal, fs)
            r_pairs, _, _, r_missed, r_extra = score(truth, ref, tol, limit)
            totals["ref"] += [len(r_pairs), len(r_missed), len(r_extra)]
            row.update(ref_fn=len(r_missed), ref_fp=len(r_extra))
        per_record.append(row)
        print(f"  {rid}: {tp + fn} beats, ours TP {tp} FN {fn} FP {fp}" + (f"; reference FN {row['ref_fn']} FP {row['ref_fp']}" if with_reference else ""), flush=True)
    return per_record, totals, symbol_hits, np.array(errors), np.array(latencies), near_counts


def rates(tp, fn, fp):
    return 100.0 * tp / max(tp + fn, 1), 100.0 * tp / max(tp + fp, 1)


def report(split, tolerance_ms, per_record, totals, symbol_hits, errors, latencies, near_counts, with_reference):
    print(f"== {split}, tolerance {tolerance_ms:g} ms, {len(per_record)} records" + ("   (test split: use it once, never tune on it)" if split == "test" else ""))
    print(f"  {'detector':<34}{'beats':>8}{'TP':>8}{'FN':>7}{'FP':>7}{'Se, %':>8}{'PPV, %':>8}")
    for name, key in (("ours (streaming, causal)", "ours"), ("wfdb xqrs_detect (offline reference)", "ref")):
        if key == "ref" and not with_reference:
            continue
        tp, fn, fp = totals[key]
        se, ppv = rates(tp, fn, fp)
        print(f"  {name:<34}{tp + fn:>8}{tp:>8}{fn:>7}{fp:>7}{se:>8.2f}{ppv:>8.2f}")
    per_se = [rates(r["tp"], r["fn"], r["fp"]) for r in per_record]
    print(f"  per record (ours): Se median {np.median([s for s, _ in per_se]):.2f}, min {min(s for s, _ in per_se):.2f}; "
          f"PPV median {np.median([p for _, p in per_se]):.2f}, min {min(p for _, p in per_se):.2f}")
    print("  ours, Se by annotation symbol (N normal, L/R bundle branch block, V ventricular, A atrial premature, F/f fusion, ...):")
    for symbol, (tp, fn) in sorted(symbol_hits.items(), key=lambda kv: -(kv[1][0] + kv[1][1])):
        if tp + fn >= 20:
            print(f"    {symbol}: {tp + fn:>6} beats, Se {100.0 * tp / (tp + fn):6.2f} %  (missed {fn})")
    print(f"  ours, errors near noise marks (within {NEAR_NOISE_S:g} s): FN {near_counts[0]} near / {near_counts[1]} elsewhere; FP {near_counts[2]} near / {near_counts[3]} elsewhere")
    if len(errors):
        print(f"  ours, R position error vs annotation, ms: median {np.median(errors):+.1f}, 95% of |error| below {np.percentile(np.abs(errors), 95):.1f}")
        print(f"  ours, latency, ms: median {np.median(latencies):.0f}, 95% {np.percentile(latencies, 95):.0f}, max {latencies.max():.0f}")
    worst = sorted(per_record, key=lambda r: -(r["fn"] + r["fp"]))[:8]
    print("  records with most errors (ours):  " + "; ".join(f"{r['record']}: FN {r['fn']} FP {r['fp']} of {r['beats']}" for r in worst))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    parser.add_argument("--records", nargs="+", default=None, help="only these records (a quick check)")
    parser.add_argument("--tolerance-ms", type=float, default=50.0)
    parser.add_argument("--no-reference", action="store_true", help="do not run wfdb xqrs_detect")
    args = parser.parse_args()
    try:
        config = load_config()
        protocol = load_protocol(args.protocol)
        for split in args.splits:
            if args.records:
                bad = [r for r in args.records if r not in protocol["splits"][split]]
                if bad:
                    print(f"note: {bad} are not in split {split}; they are evaluated anyway")
            result = evaluate(Path(args.dir), protocol, split, config, args.tolerance_ms, args.records, not args.no_reference)
            report(split, args.tolerance_ms, *result, not args.no_reference)
    except (ConfigError, DatasetError, PreprocessingError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
