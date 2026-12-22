"""Copy the saved experiment results (experiments\\<name>\\results.json) into the table `evaluation_results` of the database (step 6.8b, TD-54).

Nothing is recomputed, retrained or re-evaluated; the test split is not touched and its marker is not read. Every number of a results file becomes one row
(model, split, experiment, metric name = path inside the file, value, details with the source and the context); texts such as verdicts become rows without a value.
A repeated run replaces the rows of the same experiment: no duplicates. Use --dry-run to see the counts without writing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.evaluation import StoreError, discover, store_file
from ecg_phase_ai.storage import StorageError, open_database, resolve_database_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="experiments", help="folder with one sub-folder per experiment, each with results.json")
    parser.add_argument("--db", default=None, help="database file (default: the configured path)")
    parser.add_argument("--only", nargs="+", default=None, help="store only these experiment folders")
    parser.add_argument("--dry-run", action="store_true", help="count the rows, write nothing")
    args = parser.parse_args()
    try:
        files = discover(args.root)
        if args.only:
            files = [f for f in files if f.parent.name in args.only]
        if not files:
            print(f"error: no results.json found in {args.root}\\*\\ (check --root / --only)", file=sys.stderr)
            return 1
        for f in files:  # every file must be readable before anything is written
            store_file(None, f, dry_run=True)
        config = load_config()
        db_path = Path(args.db) if args.db else resolve_database_path(config.storage)
        conn = open_database(db_path, config.storage)
        print(f"database: {db_path}{'  (dry run, nothing is written)' if args.dry_run else ''}")
        print(f"{'experiment':<28}{'rows':>8}{'numbers':>9}{'texts':>7}  not stored (list values / not finite / null / long text)")
        total = 0
        for f in files:
            r = store_file(conn, f, dry_run=args.dry_run)
            total += r["rows"]
            print(f"{r['experiment']:<28}{r['rows']:8d}{r['numeric']:9d}{r['text']:7d}  {r['not_stored_list_values']} / {r['not_finite']} / {r['null']} / {r['long_text']}")
        print(f"total rows: {total}")
        if not args.dry_run:
            n = conn.execute("SELECT COUNT(*) FROM evaluation_results").fetchone()[0]
            print(f"rows in evaluation_results now: {n}")
        conn.close()
    except (ConfigError, StoreError, StorageError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
