"""Measure the signal-quality check against the injection log of a synthetic dataset (step 3.2).

    python scripts\\generate_dataset.py --out data\\generated\\quality_eval --counts normal=20 mild=6 moderate=6 severe=6 noise_artifacts=60 --seed 123
    python scripts\\evaluate_quality.py data\\generated\\quality_eval            # train and val
    python scripts\\evaluate_quality.py data\\generated\\quality_eval --splits val

For every record: filter, fix the reference amplitudes (robust scale and R height) on the first 15 s (the records start with normal
rhythm), run the quality check, then compare each 1-s block with the true labels.

    artifact block   at least half of the block lies inside an artifact episode
    clean block      no artifact and no pathology sample inside
    pathology block  pathology but no artifact inside (must NOT be flagged)

Thresholds are chosen on TRAIN only. Do not look at the test split while tuning: use it once (R-04).
"""

import argparse
import sys
from collections import defaultdict

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import load_record, load_splits
from ecg_phase_ai.pipeline import compute_reference
from ecg_phase_ai.preprocessing import CausalFilter, PreprocessingError, QualityAssessor

NAMES = {101: "baseline_wander", 102: "powerline", 103: "muscle_noise", 104: "dropout", 105: "saturation"}
SEVERITY = {1: "mild", 2: "moderate", 3: "severe"}
ORDER = ["mild", "moderate", "severe", "all"]


def evaluate(dataset_dir, split, config):
    fs = config.signal.sampling_rate_hz
    artifact = defaultdict(lambda: [0, 0])
    groups = {"clean": [0, 0], "pathology": [0, 0], "partial artifact": [0, 0]}
    for record_id in load_splits(dataset_dir)[split]:
        record = load_record(dataset_dir, record_id)
        out = CausalFilter(config.preprocessing, fs).process(np.asarray(record.signal, dtype=float))
        ref = compute_reference(config, fs, np.asarray(record.signal, dtype=float)[: int(15 * fs)])
        for block in QualityAssessor(config.preprocessing, fs, ref.scale, qrs_height=ref.qrs_height).process(out.raw, out.bad):
            sl = slice(block.start_sample, block.end_sample)
            kind, kind_type, level = record.labels.kind[sl], record.labels.anomaly_type[sl], record.labels.severity[sl]
            flagged = not block.ok
            if np.mean(kind == 2) >= 0.5:
                name = NAMES[int(np.bincount(kind_type[kind == 2]).argmax())]
                for key in ((name, SEVERITY[int(level.max())]), (name, "all")):
                    artifact[key][0] += 1
                    artifact[key][1] += flagged
            elif np.any(kind == 2):
                groups["partial artifact"][0] += 1
                groups["partial artifact"][1] += flagged
            elif np.any(kind == 1):
                groups["pathology"][0] += 1
                groups["pathology"][1] += flagged
            else:
                groups["clean"][0] += 1
                groups["clean"][1] += flagged
    return artifact, groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="dataset directory made by generate_dataset.py")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    args = parser.parse_args()
    try:
        config = load_config()
        for split in args.splits:
            artifact, groups = evaluate(args.dataset, split, config)
            print(f"== {split}" + ("   (test split: use it once, never tune on it)" if split == "test" else ""))
            for name, (n, flagged) in groups.items():
                print(f"  {name + ' blocks flagged':<30} {flagged:>5}/{n:<6} = {100 * flagged / max(n, 1):5.1f}%")
            for key in sorted(artifact, key=lambda k: (k[0], ORDER.index(k[1]))):
                n, flagged = artifact[key]
                print(f"  {key[0]:<16} {key[1]:<9} flagged {flagged:>4}/{n:<4} = {100 * flagged / n:4.0f}%")
    except (ConfigError, PreprocessingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
