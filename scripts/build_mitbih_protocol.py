"""Fix the MIT-BIH protocol: excluded records and the split into train / val / test BY RECORD (step 3.4).

    python scripts\\build_mitbih_protocol.py                 # reads data\\raw\\mitdb, writes data\\metadata\\mitbih_protocol.json
    python scripts\\build_mitbih_protocol.py --seed 42 --force

Rules (TD-28): channel MLII by name; records with paced beats are excluded; the remaining records are split 60/20/20
inside three groups by the share of normal beats (mostly normal / mixed / mostly abnormal) from a fixed seed.
The file is written once; to change it, use --force (the lists must not change after results were looked at).
"""

import argparse
import sys
from pathlib import Path

from ecg_phase_ai.datasets import DatasetError, build_protocol, record_stats, save_protocol
from ecg_phase_ai.datasets.mitbih import DEFAULT_SEED, GROUPS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--out", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true", help="overwrite an existing protocol file")
    args = parser.parse_args()
    out = Path(args.out)
    try:
        if out.exists() and not args.force:
            print(f"error: {out} exists; the lists must stay fixed. Use --force only on purpose.", file=sys.stderr)
            return 1
        directory = Path(args.dir)
        names = sorted(p.stem for p in directory.glob("*.hea"))
        if not names:
            print(f"error: no records in {directory}; run scripts/inspect_mitbih.py first", file=sys.stderr)
            return 1
        stats = {name: record_stats(directory, name) for name in names}
        protocol = build_protocol(stats, seed=args.seed)
        save_protocol(protocol, out)
    except (DatasetError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"records: {len(names)}; excluded: {len(protocol['excluded'])} -> {protocol['excluded']}")
    print(f"{'split':<6}{'records':>8}{'beats':>9}{'normal':>9}{'N share':>9}   by group")
    for split, ids in protocol["splits"].items():
        beats = sum(protocol["stats"][r]["n_beats"] for r in ids)
        normal = sum(protocol["stats"][r]["n_normal"] for r in ids)
        by_group = ", ".join(f"{g}={sum(1 for r in ids if protocol['group_of'][r] == g)}" for g in GROUPS)
        print(f"{split:<6}{len(ids):>8}{beats:>9}{normal:>9}{normal / max(beats, 1):>9.2f}   {by_group}")
    for split, ids in protocol["splits"].items():
        print(f"{split}: {' '.join(ids)}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
