"""Measure how the statistics of detected R peaks differ between clean, pathological and artifact windows (step 3.6, D2).

    python scripts\\measure_rpeak_quality.py --synthetic data\\generated\\quality_eval          # synthetic + MIT-BIH, train and val
    python scripts\\measure_rpeak_quality.py --splits train                                     # MIT-BIH train only
    python scripts\\measure_rpeak_quality.py --window 10 --workers 4
    python scripts\\measure_rpeak_quality.py --grid --synthetic data\\generated\\quality_eval   # also the share of windows beyond candidate thresholds

This script only MEASURES: it prints the distribution of every statistic (cycle_analysis.beat_stats) for every kind
of window. No threshold is set here and no flag is produced. The thresholds of the R-peak quality check are chosen
afterwards, on TRAIN, from these tables (METHODOLOGY 5.4). The test split is not available in this script.

Windows do not overlap and start at 0; windows that start before 15 s are skipped (the detector learns its thresholds
and the reference amplitude is fixed on those 15 s). Window labels:
    synthetic   artifact (at least half of the samples inside an artifact episode, by the type of the artifact),
                partial artifact (some artifact samples), pathology (pathology, no artifact), clean
    MIT-BIH     the rule of TD-28: artifact (a noise mark inside), normal (all beats N), pathology, empty (no beats)
"""

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.cycle_analysis import FEATURES, RPeakDetector, beat_window_features, peak_amplitudes
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol, load_record, load_splits, window_label
from ecg_phase_ai.preprocessing import CausalFilter, FrozenNormalizer, PreprocessingError

REFERENCE_S = 15.0
ARTIFACT_NAMES = {101: "baseline_wander", 102: "powerline", 103: "muscle_noise", 104: "dropout", 105: "saturation"}
QUANTILES = (0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0)
HEADERS = ("min", "1%", "5%", "50%", "95%", "99%", "max")


def window_rows(signal, fs, config, window_s, label_of):
    """[(label, features)] for every window of one record; label_of(start, stop) gives the label (None: skip)."""
    out = FilterAndDetect(signal, fs, config)
    rows = []
    length = int(round(window_s * fs))
    for start in range(0, len(signal) - length + 1, length):
        if start < REFERENCE_S * fs:
            continue
        label = label_of(start, start + length)
        if label is None:
            continue
        rows.append((label, beat_window_features(out.beats, out.amplitudes, start, start + length, fs)))
    return rows


class FilterAndDetect:
    """Filtered signal, reference amplitude, detected beats and their amplitudes (in units of the reference)."""

    def __init__(self, signal, fs, config):
        filtered = CausalFilter(config.preprocessing, fs).process(np.asarray(signal, dtype=float))
        scale = FrozenNormalizer.from_reference(filtered.signal[: int(REFERENCE_S * fs)]).scale
        found = RPeakDetector(config.rpeak, fs).process(filtered.raw)
        self.beats = np.array(sorted({b.sample for b in found}), dtype=int)
        self.amplitudes = peak_amplitudes(filtered.signal, self.beats, fs) / scale


def synthetic_job(job):
    directory, rid, config, window_s = job
    rec = load_record(directory, rid)
    fs = float(rec.fs)
    kind, kind_type = rec.labels.kind, rec.labels.anomaly_type

    def label_of(start, stop):
        k, t = kind[start:stop], kind_type[start:stop]
        if np.mean(k == 2) >= 0.5:
            return "artifact: " + ARTIFACT_NAMES[int(np.bincount(t[k == 2]).argmax())]
        if np.any(k == 2):
            return "partial artifact"
        return "pathology" if np.any(k == 1) else "clean"

    return window_rows(np.asarray(rec.signal, dtype=float), fs, config, window_s, label_of)


def mitbih_job(job):
    directory, rid, channel, config, window_s = job
    rec = load_mitbih_record(directory, rid, channel)

    def label_of(start, stop):
        label = window_label(rec, start, stop)
        return None if label == "empty" else label

    return window_rows(rec.signal, rec.fs, config, window_s, label_of)


def collect(rows_by_record):
    table = defaultdict(lambda: defaultdict(list))
    for rows in rows_by_record:
        for label, features in rows:
            table[label]["windows"].append(1.0)
            for name in FEATURES:
                table[label][name].append(features[name])
    return table


def show(title, table):
    print(f"== {title}")
    labels = sorted(table)
    print("  windows: " + "; ".join(f"{label} {len(table[label]['windows'])}" for label in labels))
    for name in FEATURES:
        print(f"  {name}   (NaN: not computed, too few beats; shown as 'n/a' windows)")
        print(f"    {'':<26}{'n':>6}{'n/a':>6}" + "".join(f"{h:>9}" for h in HEADERS))
        for label in labels:
            values = np.asarray(table[label][name], dtype=float)
            ok = values[np.isfinite(values)]
            cells = "".join(f"{np.quantile(ok, q):9.3f}" for q in QUANTILES) if len(ok) else "".join(f"{'-':>9}" for _ in QUANTILES)
            print(f"    {label:<26}{len(ok):>6}{len(values) - len(ok):>6}{cells}")


GRID = {  # feature -> (direction, candidate thresholds): a window is "beyond" when feature < t ("below") or feature > t ("above")
    "rr_min_s": ("below", (0.25, 0.30, 0.35, 0.40)),
    "longest_gap_s": ("above", (1.5, 2.0, 2.5, 3.0, 3.5)),
}


def show_grid(title, table):
    """Share of windows of every kind beyond each candidate threshold: the data for choosing a threshold on TRAIN."""
    print(f"== candidate thresholds, {title}")
    labels = sorted(table)
    for name, (direction, thresholds) in GRID.items():
        sign = "<" if direction == "below" else ">"
        print(f"  {name} {sign} t: windows beyond t (count, share)")
        print(f"    {'':<26}{'windows':>8}" + "".join(f"{'t=' + format(t, 'g'):>14}" for t in thresholds))
        for label in labels:
            values = np.asarray(table[label][name], dtype=float)
            values = values[np.isfinite(values)]
            cells = ""
            for t in thresholds:
                n = int(np.sum(values < t if direction == "below" else values > t))
                cells += f"{n:>6} {100.0 * n / max(len(values), 1):5.1f}%"[-14:].rjust(14)
            print(f"    {label:<26}{len(values):>8}{cells}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--synthetic", default=None, help="synthetic dataset directory (also measured)")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"], help="the test split is not available here")
    parser.add_argument("--grid", action="store_true", help="also print the share of windows beyond candidate thresholds")
    parser.add_argument("--window", type=float, default=10.0, help="window length, seconds")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        config = load_config()
        protocol = load_protocol(args.protocol)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for split in args.splits:
                if args.synthetic:
                    ids = load_splits(args.synthetic)[split]
                    rows = pool.map(synthetic_job, [(args.synthetic, rid, config, args.window) for rid in ids])
                    table = collect(rows)
                    show(f"synthetic {split} ({len(ids)} records, windows of {args.window:g} s)", table)
                    if args.grid:
                        show_grid(f"synthetic {split}", table)
                ids = protocol["splits"][split]
                rows = pool.map(mitbih_job, [(Path(args.dir), rid, protocol["channel"], config, args.window) for rid in ids])
                table = collect(rows)
                show(f"MIT-BIH {split} ({len(ids)} records, windows of {args.window:g} s)", table)
                if args.grid:
                    show_grid(f"MIT-BIH {split}", table)
    except (ConfigError, DatasetError, PreprocessingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
