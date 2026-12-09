"""Measure the R-peak dropout check (step 3.6, TD-32) on MIT-BIH records.

    python scripts\\evaluate_gaps_mitbih.py                 # train and val
    python scripts\\evaluate_gaps_mitbih.py --splits val --records 207

The streaming detector and the gap monitor (limit rpeak.gap_max_s) run over every record. Each closed gap is compared with the
annotated beats of the record:

    justified     no annotated beat lies strictly inside the gap: the record really has a stretch longer than the limit without a beat
                  (long pause, flutter, lost signal); flagging it is right
    unjustified   annotated beats lie inside the gap: the detector lost them; the flag is a false alarm of the detection

It also prints the share of the record time the flag covers. The test split is not available here.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.cycle_analysis import GapMonitor, RPeakDetector
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol
from ecg_phase_ai.preprocessing import CausalFilter, PreprocessingError


def record_job(job):
    directory, rid, channel, config = job
    rec = load_mitbih_record(directory, rid, channel)
    fs = rec.fs
    out = CausalFilter(config.preprocessing, fs).process(rec.signal)
    detector, monitor = RPeakDetector(config.rpeak, fs), GapMonitor(config.rpeak, fs)
    gaps, open_samples, position = [], 0, 0
    chunk = int(fs)  # 1 s chunks; closed gaps do not depend on the chunk size
    for a in range(0, len(out.raw), chunk):
        piece = out.raw[a : a + chunk]
        position += len(piece)
        gaps += monitor.process(detector.process(piece), position)
        open_samples += len(piece) if monitor.open else 0
    rows = []
    for g in gaps:
        inside = int(np.sum((rec.beat_samples > g.start) & (rec.beat_samples < g.end)))
        rows.append((g.start / fs, g.end / fs, g.duration_s(fs), inside))
    return rid, rows, len(out.raw) / fs, open_samples / fs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"], help="the test split is not available here")
    parser.add_argument("--records", nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        config = load_config()
        protocol = load_protocol(args.protocol)
        print(f"limit: {config.rpeak.gap_max_s:g} s without a detected beat")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for split in args.splits:
                ids = args.records or protocol["splits"][split]
                results = list(pool.map(record_job, [(Path(args.dir), rid, protocol["channel"], config) for rid in ids]))
                total_s = sum(r[2] for r in results)
                gaps = [(rid, *row) for rid, rows, _, _ in results for row in rows]
                justified = [g for g in gaps if g[4] == 0]
                print(f"== {split} ({len(results)} records, {total_s / 3600:.2f} h): {len(gaps)} closed gaps, "
                      f"{len(justified)} justified (no annotated beat inside), {len(gaps) - len(justified)} unjustified (detector lost beats)")
                print(f"   time under an open or closed gap flag: {100 * sum(g[3] for g in gaps) / total_s:.2f} % of the record time")
                for rid, start, end, dur, inside in sorted(gaps, key=lambda g: -g[3])[:12]:
                    print(f"   record {rid}: {start:8.1f} - {end:8.1f} s, {dur:5.1f} s, annotated beats inside: {inside}")
    except (ConfigError, DatasetError, PreprocessingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
