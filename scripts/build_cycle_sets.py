"""Cycle sets for the models: the ECG window around each R, RR, phase features, labels (Phase 5, step 5.1; TD-39).

    python scripts\\build_cycle_sets.py --synthetic data\\generated\\quality_eval --splits train val
    python scripts\\build_cycle_sets.py --no-mitbih --synthetic data\\generated\\quality_eval

Reads the phase features of Phase 4 (`data\\processed\\phase_features`, made by build_phase_features.py with the current phase
configuration) and cuts from the causal filter output the window R - 0.25 s ... R + 0.45 s (configs/cycles.yaml), divided by the
reference R height. One file pair `<record>_cycles.npz` / `.json` per record goes to `--out`; MIT-BIH ids are prefixed `mitbih_`.
Only train and val exist here; the test split is not available (R-04). Nothing is trained or measured: the summary only counts cycles,
labels and the clean normal cycles the autoencoders will be trained on. If the phase features of a record are missing they are computed.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol, load_record, load_splits
from ecg_phase_ai.features import (
    LABEL_NAMES,
    CycleSetError,
    build_cycle_set,
    mitbih_labeler,
    normal_train_mask,
    save_cycle_set,
    synthetic_labeler,
)
from ecg_phase_ai.phase import PhaseError
from ecg_phase_ai.pipeline import extract_record_features, load_phase_features
from ecg_phase_ai.preprocessing import PreprocessingError


def job(args):
    kind, directory, rid, channel, features_dir, out, reference_s, config = args
    if kind == "synthetic":
        rec = load_record(directory, rid)
        signal, fs, name = rec.signal.astype(np.float64), rec.fs, rid
    else:
        rec = load_mitbih_record(directory, rid, channel)
        signal, fs, name = rec.signal, rec.fs, f"mitbih_{rid}"
    try:
        try:
            table, meta = load_phase_features(features_dir, name)
            computed = False
        except OSError:
            table, meta = extract_record_features(config, fs, signal, reference_s=reference_s)
            computed = True
        labeler = synthetic_labeler(rec) if kind == "synthetic" else mitbih_labeler(rec, fs)
        cs = build_cycle_set(config, name, kind, fs, signal, table, meta, labeler=labeler)
    except (PreprocessingError, PhaseError, CycleSetError) as exc:
        return name, None, str(exc), False
    save_cycle_set(out, cs, config)
    return name, cs, None, computed


def show(title, results):
    print(f"== {title}")
    good = [cs for _, cs, _, _ in results if cs is not None]
    for name, cs, err, _ in results:
        if cs is None:
            print(f"   skipped {name}: {err}")
    n_computed = sum(1 for _, cs, _, c in results if cs is not None and c)
    if n_computed:
        print(f"   phase features were not found for {n_computed} records and were computed")
    if not good:
        print("   no records")
        return
    n = sum(len(c) for c in good)
    ok = sum(int(c.window_ok.sum()) for c in good)
    print(f"   {len(good)} records, {n} cycles, window inside the record: {ok}; window length {good[0].window_n} samples "
          f"({good[0].pre_n} before R, {good[0].post_n} after)")
    labels = np.concatenate([c.label for c in good])
    print("   window labels: " + ", ".join(f"{LABEL_NAMES[k]} {100 * np.mean(labels == k):.1f} %" for k in range(len(LABEL_NAMES))))
    for v in ("v1", "v2"):
        cov = sum(int(c.covered[v].sum()) for c in good)
        train = sum(int(normal_train_mask(c, v).sum()) for c in good)
        recs = sum(1 for c in good if normal_train_mask(c, v).any())
        print(f"   {v.upper()}: phase features covered {cov}; clean normal cycles for training {train} (from {recs} records)")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--synthetic", default=None)
    parser.add_argument("--no-mitbih", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"], help="the test split is not available here")
    parser.add_argument("--features", default="data/processed/phase_features")
    parser.add_argument("--out", default="data/processed/cycle_sets")
    parser.add_argument("--reference-s", type=float, default=15.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        config = load_config()
        protocol = None if args.no_mitbih else load_protocol(args.protocol)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for split in args.splits:
                if args.synthetic:
                    ids = load_splits(args.synthetic)[split]
                    res = list(pool.map(job, [("synthetic", args.synthetic, rid, None, args.features, args.out, args.reference_s, config) for rid in ids]))
                    show(f"synthetic {split} ({len(ids)} records)", res)
                if protocol is not None:
                    ids = protocol["splits"][split]
                    res = list(pool.map(job, [("mitbih", Path(args.dir), rid, protocol["channel"], args.features, args.out, args.reference_s, config) for rid in ids]))
                    show(f"MIT-BIH {split} ({len(ids)} records)", res)
    except (ConfigError, DatasetError, PreprocessingError, PhaseError, CycleSetError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
