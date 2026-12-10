"""Phase features per cardiac cycle for V1 and V2, saved separately from the raw signal (Phase 4, step 4.5; TD-38).

    python scripts\\build_phase_features.py --synthetic data\\generated\\quality_eval                     # train and val
    python scripts\\build_phase_features.py --synthetic data\\generated\\quality_eval --splits train --no-mitbih

For every record: the ordinary causal pipeline (filter, R peaks, cycles) and the phase variants V1 (wide band) and V2 (band-pass in front of the
Hilbert transformer) are run over the record in chunks of 1 s; the 7 features of each cycle (see ecg_phase_ai.phase.cycle_features) are written to
<out>/<record>_phase.npz + <record>_phase.json (features, masks "defined", cycle positions, RR, ready_at; the JSON holds the parameters and the
reference amplitudes). The reference segment is the first --reference-s seconds of the record (15 s), as for the quality check.
A summary per split is printed: number of cycles, how many are covered by the settled phase output, the share of cycles with each feature
defined, and how much later than the cycle becomes known (complete_at) its features are ready (ready_at).

Splits: train and val only. The test split is not available here (R-04): features of test records are made in Phase 6 by a separate decision.
MIT-BIH: the first --seconds of each record (default: the whole record); the files are named mitbih_<record>.
The features are properties of the signal; whether they help to detect anomalies is decided in Exp. 3.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol, load_record, load_splits
from ecg_phase_ai.phase import FEATURE_NAMES, PhaseError
from ecg_phase_ai.pipeline import VARIANTS, extract_record_features, save_phase_features
from ecg_phase_ai.preprocessing import PreprocessingError


def job(args):
    kind, directory, rid, channel, out, reference_s, seconds, config = args
    if kind == "synthetic":
        rec = load_record(directory, rid)
        signal, fs, name = rec.signal, rec.fs, rid
    else:
        rec = load_mitbih_record(directory, rid, channel)
        signal, fs, name = (rec.signal if seconds is None else rec.signal[: int(seconds * rec.fs)]), rec.fs, f"mitbih_{rid}"
    try:
        table, meta = extract_record_features(config, fs, signal, reference_s=reference_s)
    except (PreprocessingError, PhaseError) as exc:
        return name, None, str(exc)
    save_phase_features(out, name, table, meta)
    return name, table, None


def show(title, results):
    print(f"== {title}")
    good = [t for _, t, e in results if t is not None]
    for name, t, e in results:
        if t is None:
            print(f"   skipped {name}: {e}")
    if not good:
        print("   no records")
        return
    for v in VARIANTS:
        n = sum(len(t.index) for t in good)
        cov = sum(int(t.covered[v].sum()) for t in good)
        defined = np.concatenate([t.defined[v][t.covered[v]] for t in good]).mean(axis=0) if cov else np.zeros(len(FEATURE_NAMES))
        lag = np.concatenate([(t.ready_at[v] - t.complete_at) / t.fs for t in good]) * 1000.0
        print(f"   {v.upper()}: {len(good)} records, {n} cycles, covered {cov}; features defined, % of covered cycles: "
              + ", ".join(f"{name} {100 * d:.0f}" for name, d in zip(FEATURE_NAMES, defined)))
        print(f"       ready_at - complete_at (ms): p50 {np.median(lag):.0f}, p95 {np.percentile(lag, 95):.0f}, max {lag.max():.0f}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--synthetic", default=None)
    parser.add_argument("--no-mitbih", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"], help="the test split is not available here")
    parser.add_argument("--out", default="data/processed/phase_features")
    parser.add_argument("--reference-s", type=float, default=15.0)
    parser.add_argument("--seconds", type=float, default=None, help="MIT-BIH: use only the first this many seconds of each record")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        config = load_config()
        protocol = None if args.no_mitbih else load_protocol(args.protocol)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for split in args.splits:
                if args.synthetic:
                    ids = load_splits(args.synthetic)[split]
                    res = list(pool.map(job, [("synthetic", args.synthetic, rid, None, args.out, args.reference_s, None, config) for rid in ids]))
                    show(f"synthetic {split} ({len(ids)} records)", res)
                if protocol is not None:
                    ids = protocol["splits"][split]
                    res = list(pool.map(job, [("mitbih", Path(args.dir), rid, protocol["channel"], args.out, args.reference_s, args.seconds, config) for rid in ids]))
                    show(f"MIT-BIH {split} ({len(ids)} records)", res)
    except (ConfigError, DatasetError, PreprocessingError, PhaseError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
