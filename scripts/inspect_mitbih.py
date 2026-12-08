"""Download MIT-BIH Arrhythmia Database (once) and print what is in it (step 3.4, before decisions TD-07).

    python scripts\\inspect_mitbih.py                       # download to data\\raw\\mitdb if missing, then summarize
    python scripts\\inspect_mitbih.py --no-download         # only read what is already there

Prints, per record: sampling rate, length, channel names, number of annotations by symbol; marks records with
paced beats. Writes data\\metadata\\mitbih_summary.json. Nothing is decided here: the output is the basis for
the decisions (channel, paced records, annotation -> label rule, train/val/test lists).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import wfdb

DB = "mitdb"
PACED_SYMBOLS = {"/", "f"}  # paced beat, fusion of paced and normal
NOISE_SYMBOLS = {"~", "|", "x"}  # signal quality change, isolated artifact, non-conducted P wave (listed for reference)


def record_names(directory: Path) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.hea"))


def summarize(directory: Path, name: str) -> dict:
    header = wfdb.rdheader(str(directory / name))
    path = str(directory / name)
    if hasattr(wfdb, "read_annotations"):  # wfdb 6: new name and signature
        ann = wfdb.read_annotations(path, annotator="atr")
    else:  # wfdb 4 and 5
        ann = wfdb.rdann(path, "atr")
    symbols = Counter(ann.symbol)
    return {
        "record": name,
        "fs": float(header.fs),
        "n_samples": int(header.sig_len),
        "duration_s": round(header.sig_len / header.fs, 1),
        "channels": list(header.sig_name),
        "symbols": dict(sorted(symbols.items())),
        "n_annotations": int(len(ann.symbol)),
        "paced": bool(PACED_SYMBOLS & set(symbols)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--out", default="data/metadata/mitbih_summary.json")
    args = parser.parse_args()
    directory = Path(args.dir)
    try:
        if not args.no_download and not (directory.is_dir() and record_names(directory)):
            print(f"downloading {DB} to {directory} (one time, about 100 MB) ...")
            directory.mkdir(parents=True, exist_ok=True)
            wfdb.dl_database(DB, str(directory))
        names = record_names(directory)
        if not names:
            print(f"error: no records in {directory}; run without --no-download", file=sys.stderr)
            return 1
        rows = []
        for name in names:
            try:
                rows.append(summarize(directory, name))
            except Exception as exc:  # a damaged record must not hide the others
                print(f"warning: record {name} could not be read: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"{'record':>6} {'fs':>5} {'min':>5}  {'channels':<14} {'beats+ann':>9}  paced  symbols")
    total = Counter()
    for r in rows:
        total.update(r["symbols"])
        symbols = " ".join(f"{k}:{v}" for k, v in r["symbols"].items())
        print(f"{r['record']:>6} {r['fs']:5.0f} {r['duration_s'] / 60:5.1f}  {','.join(r['channels']):<14} {r['n_annotations']:9d}  {'PACED' if r['paced'] else '     '}  {symbols}")
    print()
    print(f"records: {len(rows)}; sampling rates: {sorted({r['fs'] for r in rows})}")
    print("channel sets:", dict(Counter(tuple(r["channels"]) for r in rows)))
    print("records without MLII:", [r["record"] for r in rows if "MLII" not in r["channels"]])
    print("paced records:", [r["record"] for r in rows if r["paced"]])
    print("all annotation symbols:", " ".join(f"{k}:{v}" for k, v in sorted(total.items())))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
