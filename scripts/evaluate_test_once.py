"""The one evaluation of the frozen Phase 3 components on the TEST records of MIT-BIH (step 3.6; R-04, SRS 20.1).

    python scripts\\evaluate_test_once.py

Run it ONCE, when nothing is going to be tuned any more. It measures, with the parameters of configs/ as they are now:

    1. the R-peak detector against the beat annotations (tolerance 50 ms and 150 ms), with the offline wfdb reference for comparison
    2. the block quality check of step 3.2 (normal / pathology / noise-mark blocks flagged)
    3. the R-peak dropout check (closed gaps, justified or not)

and prints, then saves, the result to reports/test_evaluation.txt. After the run it writes data/metadata/test_evaluation_done.json
(time, SHA-256 of every config file and of the protocol). While that file exists the script refuses to run again:
a second look at the test split after seeing the first would make it a validation split. --force overrides this and the
override is written into the new marker (`reruns`). No result is tuned, hidden or replaced afterwards: the report is
copied into the documents as it is, whether it is good or bad.
"""

import argparse
import contextlib
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_gaps_mitbih as gaps_script  # noqa: E402
import evaluate_quality_mitbih as quality_script  # noqa: E402
import evaluate_rpeaks_mitbih as rpeak_script  # noqa: E402

from ecg_phase_ai.config import ConfigError, load_config  # noqa: E402
from ecg_phase_ai.datasets import DatasetError, load_protocol  # noqa: E402
from ecg_phase_ai.preprocessing import PreprocessingError  # noqa: E402

SPLIT = "test"
TOLERANCES_MS = (50.0, 150.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(config_dir: Path, protocol_path: Path) -> dict:
    files = {p.name: sha256(p) for p in sorted(config_dir.glob("*.yaml"))}
    return {"configs": files, "protocol": sha256(protocol_path)}


def measure(directory: Path, protocol: dict, config, workers: int) -> str:
    """Run the three evaluations on the test records and return everything printed."""
    buffer = io.StringIO()
    ids = protocol["splits"][SPLIT]
    with contextlib.redirect_stdout(buffer):
        print(f"TEST evaluation, {len(ids)} records: {', '.join(ids)}")
        for tolerance in TOLERANCES_MS:
            result = rpeak_script.evaluate(directory, protocol, SPLIT, config, tolerance, None, True)
            rpeak_script.report(SPLIT, tolerance, *result, True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [(directory, rid, protocol["channel"], config) for rid in ids]
            print()
            quality_script.report(SPLIT, list(pool.map(quality_script.record_job, jobs)))
            print()
            print(f"R-peak dropout check, limit {config.rpeak.gap_max_s:g} s")
            gaps_script.report(SPLIT, list(pool.map(gaps_script.record_job, jobs)))
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--report", default="reports/test_evaluation.txt")
    parser.add_argument("--marker", default="data/metadata/test_evaluation_done.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="run again although the test split has already been used (recorded)")
    args = parser.parse_args()
    marker, report_path = Path(args.marker), Path(args.report)
    reruns = []
    if marker.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if not args.force:
            print(f"refused: the test split was already evaluated on {previous.get('time')} ({marker}); the result is in {report_path}.\n"
                  "A second run would turn it into a validation split. Use --force only if you accept that, it is written to the marker.",
                  file=sys.stderr)
            return 2
        reruns = previous.get("reruns", []) + [previous.get("time")]
    try:
        config = load_config()
        protocol = load_protocol(args.protocol)
        print_fingerprint = fingerprint(Path(args.config_dir), Path(args.protocol))
        text = measure(Path(args.dir), protocol, config, args.workers)
    except (ConfigError, DatasetError, PreprocessingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1  # nothing is written: the test split has not been used up by a failed start
    print(text)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "records": protocol["splits"][SPLIT],
                                   "reruns": reruns, **print_fingerprint}, indent=1), encoding="utf-8")
    print(f"saved: {report_path}; marker: {marker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
