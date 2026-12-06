"""Technical prototype engine (TD-17): run in its own console window.

    python scripts\\prototype_engine.py

Produces a TEST SINE signal (not ECG). Stop with Ctrl+C.
"""

import argparse
import sys
from pathlib import Path

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.storage import StorageError, resolve_database_path
from ecg_phase_ai.streaming._prototype import EngineAlreadyRunning, run_engine


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", help="database file (default: from configs/storage.yaml)")
    parser.add_argument("--publish-ms", type=int, help="snapshot period (default: ui.refresh_interval_ms)")
    parser.add_argument("--max-runtime-s", type=float, help="exit after this many seconds (safety for tests)")
    args = parser.parse_args()

    try:
        config = load_config()
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}")
        return 1

    db_path = Path(args.db) if args.db else resolve_database_path(config.storage)
    publish_s = args.publish_ms / 1000.0 if args.publish_ms else None
    try:
        run_engine(db_path, config, publish_interval_s=publish_s, max_runtime_s=args.max_runtime_s)
    except EngineAlreadyRunning as exc:
        print(f"[engine] {exc}")
        return 2
    except StorageError as exc:
        print(f"[engine] storage error: {exc}")
        return 3
    except KeyboardInterrupt:
        print("[engine] stopped by user")
    return 0


if __name__ == "__main__":
    sys.exit(main())
