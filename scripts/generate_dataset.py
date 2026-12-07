"""Generate a synthetic ECG dataset (SRS 4.5): signals, labels, injection logs, split by record.

    python scripts\\generate_dataset.py --out data\\generated\\synthetic_v1
    python scripts\\generate_dataset.py --out data\\generated\\small --counts normal=6 mild=3 moderate=3 severe=3 noise_artifacts=3 --duration 120 --csv --force

Defaults come from configs/dataset.yaml. The dataset is reproduced exactly from the master seed.
"""

import argparse
import sys
import time
from pathlib import Path

from ecg_phase_ai.config import DATASET_KINDS, ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, build_dataset, verify_dataset
from ecg_phase_ai.generator import GeneratorError


def parse_counts(items: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        name, _, value = item.partition("=")
        if name not in DATASET_KINDS or not value.isdigit():
            raise SystemExit(f"bad --counts item {item!r}; use kind=number, kinds: {', '.join(DATASET_KINDS)}")
        counts[name] = int(value)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/generated/synthetic_v1", help="output directory")
    parser.add_argument("--counts", nargs="*", default=[], metavar="KIND=N", help="records per kind")
    parser.add_argument("--duration", type=float, default=None, help="seconds per record")
    parser.add_argument("--seed", type=int, default=None, help="master seed")
    parser.add_argument("--csv", action="store_true", help="also write CSV files")
    parser.add_argument("--force", action="store_true", help="replace a non-empty output directory")
    args = parser.parse_args()

    try:
        config = load_config()
        started = time.perf_counter()
        manifest = build_dataset(
            config,
            args.out,
            counts=parse_counts(args.counts),
            duration_s=args.duration,
            master_seed=args.seed,
            csv=True if args.csv else None,
            force=args.force,
            progress=print,
        )
    except (ConfigError, GeneratorError, DatasetError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"\nsaved: {Path(args.out).resolve()}")
    print(f"records: {manifest['n_records']}  split: {manifest['split_counts']}  "
          f"master seed: {manifest['master_seed']}  duration: {manifest['duration_s']:g} s  "
          f"time: {time.perf_counter() - started:.1f} s")
    problems = verify_dataset(args.out)
    print("check: OK" if not problems else "check: PROBLEMS\n  " + "\n  ".join(problems))
    return 0 if not problems else 2


if __name__ == "__main__":
    sys.exit(main())
