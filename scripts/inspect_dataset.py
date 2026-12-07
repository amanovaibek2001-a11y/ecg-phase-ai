"""Show what a synthetic dataset contains and verify it (checksums, splits, lengths).

    python scripts\\inspect_dataset.py data\\generated\\synthetic_v1
"""

import sys
from collections import Counter

from ecg_phase_ai.config import DATASET_KINDS
from ecg_phase_ai.datasets import DatasetError, load_manifest, load_record, load_splits, verify_dataset


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    path = sys.argv[1]
    try:
        manifest = load_manifest(path)
        splits = load_splits(path)
    except (DatasetError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"dataset   : {path}")
    print(f"records   : {manifest['n_records']}   fs: {manifest['fs']:g} Hz   duration: {manifest['duration_s']:g} s   "
          f"master seed: {manifest['master_seed']}   created: {manifest['created_at']}")
    where = {rid: part for part, ids in splits.items() for rid in ids}

    print("\nrecords per kind and split")
    print(f"{'kind':<17}{'train':>7}{'val':>7}{'test':>7}{'total':>8}")
    for kind in DATASET_KINDS:
        ids = manifest["sets"][kind]["record_ids"]
        c = Counter(where[rid] for rid in ids)
        print(f"{kind:<17}{c['train']:>7}{c['val']:>7}{c['test']:>7}{len(ids):>8}")

    events = Counter()
    for kind in DATASET_KINDS:
        for rid in manifest["sets"][kind]["record_ids"]:
            for e in load_record(path, rid).events:
                events[(e.kind, e.anomaly_type, e.severity)] += 1
    print("\ninjected events")
    for (kind, anomaly_type, severity), n in sorted(events.items()):
        print(f"  {kind:<10}{anomaly_type:<20}{severity:<10}{n:>4}")

    problems = verify_dataset(path)
    print("\ncheck: OK (checksums, lengths, splits are consistent)" if not problems else "\ncheck: PROBLEMS\n  " + "\n  ".join(problems))
    return 0 if not problems else 2


if __name__ == "__main__":
    sys.exit(main())
