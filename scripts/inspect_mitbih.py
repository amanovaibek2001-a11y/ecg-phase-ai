"""Download MIT-BIH Arrhythmia Database (missing files only, with retries) and print what is in it (step 3.4, before decisions TD-07).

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


RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109", "111", "112", "113", "114", "115", "116",
    "117", "118", "119", "121", "122", "123", "124", "200", "201", "202", "203", "205", "207", "208", "209", "210",
    "212", "213", "214", "215", "217", "219", "220", "221", "222", "223", "228", "230", "231", "232", "233", "234",
]  # the 48 records of MIT-BIH (as listed by PhysioNet)
EXTENSIONS = ("hea", "dat", "atr")
RETRIES = 5


def dat_is_complete(directory: Path, record: str) -> bool:
    """The .dat file has the size the header promises (format 212: 12 bits per sample); a cut-off download is not complete.

    A header that cannot be read, or another format, is not judged here (True).
    """
    try:
        first = (directory / f"{record}.hea").read_text(encoding="utf-8").splitlines()[0].split()
        n_sig, n_samples = int(first[1]), int(first[3])
        fmts = {line.split()[1] for line in (directory / f"{record}.hea").read_text(encoding="utf-8").splitlines()[1:1 + n_sig]}
    except (OSError, IndexError, ValueError):
        return True
    if fmts != {"212"}:
        return True
    return (directory / f"{record}.dat").stat().st_size >= -(-n_sig * n_samples * 3 // 2)


def record_names(directory: Path) -> list[str]:
    """Records that have all three files, the .dat one complete."""
    return [r for r in RECORDS if all((directory / f"{r}.{e}").is_file() and (directory / f"{r}.{e}").stat().st_size > 0 for e in EXTENSIONS)
            and dat_is_complete(directory, r)]


def download_missing(directory: Path) -> int:
    """Download only missing files, one by one, with retries; safe to run again after an interruption."""
    directory.mkdir(parents=True, exist_ok=True)
    failed = 0
    for r in RECORDS:
        for e in EXTENSIONS:
            name = f"{r}.{e}"
            target = directory / name
            if target.is_file() and target.stat().st_size > 0 and (e != "dat" or dat_is_complete(directory, r)):
                continue
            if e == "dat" and target.is_file():
                print(f"  {name} is cut off ({target.stat().st_size} bytes), downloading again")
            for attempt in range(1, RETRIES + 1):
                try:
                    wfdb.dl_files(DB, str(directory), [name], overwrite=True)
                    if target.is_file() and target.stat().st_size > 0 and (e != "dat" or dat_is_complete(directory, r)):
                        print(f"  downloaded {name}")
                        break
                except Exception as exc:
                    print(f"  {name}: attempt {attempt}/{RETRIES} failed: {exc}")
            else:
                failed += 1
                if target.is_file():
                    target.unlink()  # never keep a half-written file
    return failed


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
        if not args.no_download and len(record_names(directory)) < len(RECORDS):
            print(f"downloading missing {DB} files to {directory} (about 100 MB; safe to run again if interrupted) ...")
            failed = download_missing(directory)
            if failed:
                print(f"error: {failed} files could not be downloaded; run the command again", file=sys.stderr)
                return 1
        names = record_names(directory)
        if not names:
            print(f"error: no complete records in {directory}; run without --no-download", file=sys.stderr)
            return 1
        if len(names) < len(RECORDS):
            print(f"warning: only {len(names)} of {len(RECORDS)} records are complete", file=sys.stderr)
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
