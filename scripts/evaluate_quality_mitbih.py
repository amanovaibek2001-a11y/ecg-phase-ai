"""Measure the block quality check of step 3.2 on MIT-BIH records (step 3.6, D2; closes R-32 for the real data).

    python scripts\\evaluate_quality_mitbih.py                 # train and val
    python scripts\\evaluate_quality_mitbih.py --splits val
    python scripts\\evaluate_quality_mitbih.py --records 108 --splits train
    python scripts\\evaluate_quality_mitbih.py --grid          # shares of blocks beyond candidate thresholds (no flags)

The check works with the thresholds of configs/preprocessing.yaml. The 1-s blocks of the real records are labelled:

    normal      all beats in the block are N                     (should NOT be flagged)
    pathology   at least one beat that is not N                  (should NOT be flagged: it is what the model must find)
    artifact    a noise mark (~ or |) lies inside the block      (flagging is wanted, but the mark is only a point:
                                                                  the noise may be shorter or longer than the block)
    empty       no beat in the block (not used in the shares)

For normal blocks the script also shows the share far from any noise mark (more than 10 s): flags there are false alarms.
The reference amplitudes (robust scale and median R height) are fixed on the first 15 s of every record
(pipeline.compute_reference). --grid prints, for candidate thresholds, the share of blocks of every kind that lie beyond them:
hf_qrs (rms above 40 Hz relative to the R height, the quantity of the "noisy" flag), hf_mad (the same relative to the robust
scale: the measure used before step 3.6, for comparison) and run (longest run of consecutive samples exactly at the block
maximum or minimum, in samples: the quantity of the "clipped" flag). For the "flat" flag it prints the share of blocks BELOW a
threshold of the standard deviation of the half-second sub-windows: sub_min (the quietest sub-window: "any sub-window is flat",
the present rule with two sub-windows) and sub_max (the busiest sub-window: "all sub-windows are flat", a lost signal),
relative to the robust scale (sub_min_s, sub_max_s) and to the R height (sub_max_r, sub_min_r). Thresholds are chosen on TRAIN and checked on VAL.
The test split is not available here.
"""

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol, window_label
from ecg_phase_ai.pipeline import compute_reference
from ecg_phase_ai.preprocessing import REASONS, CausalFilter, PreprocessingError, QualityAssessor

REFERENCE_S = 15.0
FAR_S = 10.0
GRID_HF_MAD = (0.16, 0.3, 0.5, 0.8)
GRID_HF_QRS = (0.02, 0.03, 0.04, 0.05, 0.07, 0.10)
GRID_RUN = (2, 3, 5, 8, 12, 20)
GRID_FLAT_SCALE = (0.01, 0.02, 0.04, 0.08, 0.16)
GRID_FLAT_QRS = (0.002, 0.005, 0.01, 0.02, 0.04)
LABELS = ("normal-far", "normal", "pathology", "artifact")


def record_job(job):
    directory, rid, channel, config = job
    rec = load_mitbih_record(directory, rid, channel)
    fs = rec.fs
    try:
        ref = compute_reference(config, fs, rec.signal[: int(REFERENCE_S * fs)])
    except PreprocessingError as exc:
        return rid, None, str(exc)
    out = CausalFilter(config.preprocessing, fs).process(rec.signal)
    sub = int(round(config.preprocessing.quality_sub_window_s * fs))
    rows = []  # (label, far, flagged, reasons, hf/scale, hf/R, run at an extreme, sub_min/scale, sub_max/scale, sub_max/R, sub_min/R)
    for block in QualityAssessor(config.preprocessing, fs, ref.scale, qrs_height=ref.qrs_height).process(out.raw, out.bad):
        label = window_label(rec, block.start_sample, block.end_sample)
        centre = 0.5 * (block.start_sample + block.end_sample)
        far = len(rec.noise_samples) == 0 or bool(np.min(np.abs(rec.noise_samples - centre)) > FAR_S * fs)
        x = out.raw[block.start_sample : block.end_sample]
        n_sub = len(x) // sub
        sub_std = x[: n_sub * sub].reshape(n_sub, sub).std(axis=1)
        flat = (sub_std.min() / ref.scale, sub_std.max() / ref.scale, sub_std.max() / ref.qrs_height, sub_std.min() / ref.qrs_height)
        rows.append((label, far, not block.ok, block.reasons, block.hf_qrs * ref.qrs_height / ref.scale, block.hf_qrs, block.clip_run, *flat))
    return rid, rows, None


def share(flagged, n):
    return f"{flagged:>6}/{n:<6} = {100.0 * flagged / max(n, 1):5.1f}%"


def report(split, results):
    print(f"== {split} ({len(results)} records, 1-s blocks, thresholds of configs/preprocessing.yaml)")
    total = defaultdict(lambda: [0, 0])
    reasons = defaultdict(lambda: defaultdict(int))
    far_normal = [0, 0]
    per_record = []
    for rid, rows, error in results:
        if rows is None:
            print(f"  record {rid}: skipped ({error})")
            continue
        bad_in_record = 0
        for label, far, flagged, why, *_ in rows:
            if label == "empty":
                continue
            total[label][0] += 1
            total[label][1] += flagged
            for reason in why:
                reasons[label][reason] += 1
            if label == "normal" and far:
                far_normal[0] += 1
                far_normal[1] += flagged
            if label in ("normal", "pathology") and flagged:
                bad_in_record += 1
        per_record.append((bad_in_record, rid, sum(1 for r in rows if r[0] in ("normal", "pathology"))))
    for label in ("normal", "pathology", "artifact"):
        n, flagged = total[label]
        by_reason = ", ".join(f"{r} {reasons[label][r]}" for r in REASONS if reasons[label][r])
        print(f"  {label:<10} blocks flagged {share(flagged, n)}   {('(' + by_reason + ')') if by_reason else ''}")
    print(f"  normal blocks farther than {FAR_S:g} s from any noise mark, flagged {share(far_normal[1], far_normal[0])}   (false alarms)")
    worst = sorted(per_record, reverse=True)[:6]
    print("  records with most flagged normal/pathology blocks: " + "; ".join(f"{rid}: {k} of {n}" for k, rid, n in worst if k))


def grid_report(split, results):
    """Share of blocks of every kind beyond candidate thresholds (nothing is flagged here)."""
    counts = {k: 0 for k in LABELS}
    values = {"hf_mad": {k: [] for k in LABELS}, "hf_qrs": {k: [] for k in LABELS}, "run": {k: [] for k in LABELS},
              "sub_min_s": {k: [] for k in LABELS}, "sub_max_s": {k: [] for k in LABELS}, "sub_max_r": {k: [] for k in LABELS},
              "sub_min_r": {k: [] for k in LABELS}}
    for _, rows, _error in results:
        if rows is None:
            continue
        for label, far, _f, _w, hf_mad, hf_qrs, run, sub_min_s, sub_max_s, sub_max_r, sub_min_r in rows:
            kinds = [label] + (["normal-far"] if label == "normal" and far else [])
            for kind in kinds:
                if kind not in counts:
                    continue
                counts[kind] += 1
                values["hf_mad"][kind].append(hf_mad)
                values["hf_qrs"][kind].append(hf_qrs)
                values["run"][kind].append(run)
                values["sub_min_s"][kind].append(sub_min_s)
                values["sub_max_s"][kind].append(sub_max_s)
                values["sub_max_r"][kind].append(sub_max_r)
                values["sub_min_r"][kind].append(sub_min_r)
    print(f"== {split} grid: share of blocks beyond the threshold ('>' above, '<' below; normal-far: normal blocks more than {FAR_S:g} s from a noise mark)")
    print("  blocks: " + ", ".join(f"{k} {counts[k]}" for k in LABELS))
    for key, thresholds, below in (("hf_mad", GRID_HF_MAD, False), ("hf_qrs", GRID_HF_QRS, False), ("run", GRID_RUN, False),
                                   ("sub_min_s", GRID_FLAT_SCALE, True), ("sub_max_s", GRID_FLAT_SCALE, True),
                                   ("sub_max_r", GRID_FLAT_QRS, True), ("sub_min_r", GRID_FLAT_QRS, True)):
        print(f"  {key + (' <' if below else ' >'):<12}" + "".join(f"{t:>9g}" for t in thresholds))
        for kind in LABELS:
            v = np.asarray(values[key][kind], dtype=float)
            cells = "".join(f"{100.0 * float(np.mean(v < t if below else v > t)) if len(v) else float('nan'):>8.1f}%" for t in thresholds)
            print(f"    {kind:<10}" + cells)
        for kind in ("normal-far", "artifact"):
            v = np.asarray(values[key][kind], dtype=float)
            if len(v):
                print(f"    {kind + ' p50/p95/p99':<26}" + " / ".join(f"{np.percentile(v, p):.3f}" for p in (50, 95, 99)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"], help="the test split is not available here")
    parser.add_argument("--records", nargs="+", default=None, help="only these records (a quick check)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--grid", action="store_true", help="print shares beyond candidate thresholds instead of the flag report")
    args = parser.parse_args()
    try:
        config = load_config()
        protocol = load_protocol(args.protocol)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for split in args.splits:
                ids = args.records or protocol["splits"][split]
                results = list(pool.map(record_job, [(Path(args.dir), rid, protocol["channel"], config) for rid in ids]))
                (grid_report if args.grid else report)(split, results)
    except (ConfigError, DatasetError, PreprocessingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
