"""Create the SQLite database at the configured path and list its tables."""

import sys
from pathlib import Path

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.storage import SCHEMA_VERSION, open_database, resolve_database_path


def main() -> int:
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}")
        return 1
    db_path = resolve_database_path(config.storage)
    conn = open_database(db_path, config.storage)
    tables = [
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    conn.close()
    print(f"database : {Path(db_path)}")
    print(f"journal  : {mode}")
    print(f"schema v : {SCHEMA_VERSION}")
    print("tables   :", ", ".join(tables))
    return 0


if __name__ == "__main__":
    sys.exit(main())
