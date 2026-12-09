"""Find out WHY the R-peak detector makes errors on MIT-BIH records (step 3.5, diagnosis before any change).

    python scripts\\diagnose_rpeaks_mitbih.py                         # the worst train records
    python scripts\\diagnose_rpeaks_mitbih.py --records 108 200       # chosen records

Every error of our detector (tolerance 50 ms) is put into one of three kinds:
  shifted : a true beat has no match, but an unmatched detection lies within +-SHIFT_MS of it
            (the beat was found, only its position differs from the annotation by more than the tolerance);
  missed  : a true beat with no detection nearby;
  extra   : a detection with no true beat nearby.
For every record the script prints the numbers, the signed offsets of the shifted beats, the annotation symbols
of the shifted and missed beats and the 30 s intervals with most errors, and draws the worst 10 s window of each
record into reports\\diagnose_mitbih.png (green line = annotation with its symbol, blue triangle = our detection).
Look only at TRAIN records when you tune; looking at val or test records for tuning would spoil them (R-04).
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ecg_phase_ai.config import ConfigError, load_config  # noqa: E402
from ecg_phase_ai.cycle_analysis import RPeakDetector, match_beats  # noqa: E402
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol  # noqa: E402

SHIFT_MS = 150.0
END_MARGIN_S = 0.5
WORST = ["108", "200", "207", "233", "222", "210", "228", "213"]  # worst TRAIN records of the first measurement


def classify(truth, found, tol, shift):
    """(shifted [(truth idx, found idx)], missed [truth idx], extra [found idx]) for sorted position arrays."""
    pairs, miss_t, extra_f = match_beats(truth, found, tol)
    free_found = set(extra_f)
    shifted, missed = [], []
    for i in miss_t:
        candidates = [j for j in free_found if abs(found[j] - truth[i]) <= shift]
        if candidates:
            j = min(candidates, key=lambda k: abs(found[k] - truth[i]))
            free_found.discard(j)
            shifted.append((i, j))
        else:
            missed.append(i)
    return pairs, shifted, missed, sorted(free_found)


def diagnose(directory, protocol, config, rid):
    rec = load_mitbih_record(directory, rid, protocol["channel"])
    fs = rec.fs
    tol, shift = int(round(0.05 * fs)), int(round(SHIFT_MS / 1000.0 * fs))
    limit = rec.n_samples - int(END_MARGIN_S * fs)
    order = np.argsort(rec.beat_samples)
    truth, symbols = rec.beat_samples[order], rec.beat_symbols[order]
    keep_t = truth < limit
    truth, symbols = truth[keep_t], symbols[keep_t]
    found = np.array([b.sample for b in RPeakDetector(config.rpeak, fs).process(rec.signal)], dtype=int)
    found = np.sort(found[found < limit])
    pairs, shifted, missed, extra = classify(truth, found, tol, shift)
    return rec, truth, symbols, found, pairs, shifted, missed, extra


def describe(rid, rec, truth, symbols, found, pairs, shifted, missed, extra):
    fs = rec.fs
    print(f"== record {rid}: {len(truth)} beats, matched {len(pairs)}; errors: shifted {len(shifted)}, missed {len(missed)}, extra {len(extra)}")
    if shifted:
        offsets = np.array([(found[j] - truth[i]) / fs * 1000.0 for i, j in shifted])
        print(f"   shifted offsets (detection minus annotation), ms: median {np.median(offsets):+.0f}, "
              f"5% {np.percentile(offsets, 5):+.0f}, 95% {np.percentile(offsets, 95):+.0f}; "
              f"late (>0) {int((offsets > 0).sum())}, early (<0) {int((offsets < 0).sum())}")
        print("   shifted, by annotation symbol:", dict(Counter(str(symbols[i]) for i, _ in shifted).most_common(5)))
    if missed:
        print("   missed, by annotation symbol:", dict(Counter(str(symbols[i]) for i in missed).most_common(5)))
    positions = [truth[i] for i, _ in shifted] + [truth[i] for i in missed] + [found[j] for j in extra]
    if positions:
        bins = Counter(int(p // (30 * fs)) for p in positions)
        top = ", ".join(f"{b * 30 // 60}:{b * 30 % 60:02d} ({n})" for b, n in bins.most_common(4))
        print(f"   30 s intervals with most errors (min:sec, count): {top}")
    return positions


def draw(ax, rid, rec, truth, symbols, found, positions):
    fs = rec.fs
    if positions:
        bins = Counter(int(p // (10 * fs)) for p in positions)
        start = bins.most_common(1)[0][0] * int(10 * fs)
    else:
        start = 0
    stop = min(start + int(10 * fs), rec.n_samples)
    t = np.arange(start, stop) / fs
    ax.plot(t, rec.signal[start:stop], color="0.35", lw=0.7)
    for s, c in zip(truth, symbols):
        if start <= s < stop:
            ax.axvline(s / fs, color="tab:green", lw=0.8, alpha=0.7)
            ax.text(s / fs, ax.get_ylim()[1], c, fontsize=7, color="tab:green", ha="center", va="top")
    top = rec.signal[start:stop].max()
    for f in found:
        if start <= f < stop:
            ax.plot(f / fs, top, "v", color="tab:blue", ms=6)
    ax.set_title(f"record {rid}, window with most errors", fontsize=9, loc="left")
    ax.set_xlim(start / fs, stop / fs)
    ax.set_ylabel("mV")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--records", nargs="+", default=None, help="default: the worst train records")
    parser.add_argument("--out", default="reports/diagnose_mitbih.png")
    args = parser.parse_args()
    try:
        config = load_config()
        protocol = load_protocol(args.protocol)
        ids = args.records or [r for r in WORST if r in protocol["splits"]["train"]]
        outside = [r for r in ids if r not in protocol["splits"]["train"]]
        if outside:
            print(f"warning: {outside} are not train records: do not tune on what you see there (R-04)")
        results, all_offsets = [], []
        for rid in ids:
            result = diagnose(Path(args.dir), protocol, config, rid)
            positions = describe(rid, *result)
            results.append((rid, result, positions))
            all_offsets += [(result[3][j] - result[1][i]) / result[0].fs * 1000.0 for i, j in result[5]]
        if all_offsets:
            hist, edges = np.histogram(all_offsets, bins=np.arange(-150, 151, 25))
            print("== shifted beats of all listed records, offset histogram (ms):")
            print("   " + "  ".join(f"[{int(a):+d},{int(b):+d}): {n}" for a, b, n in zip(edges[:-1], edges[1:], hist)))
        if results:
            fig, axes = plt.subplots(len(results), 1, figsize=(12, 2.6 * len(results)), squeeze=False)
            for ax, (rid, result, positions) in zip(axes[:, 0], results):
                rec, truth, symbols, found = result[:4]
                draw(ax, rid, rec, truth, symbols, found, positions)
            axes[-1, 0].set_xlabel("time, s")
            fig.tight_layout()
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=120)
            print(f"saved {out}")
    except (ConfigError, DatasetError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
