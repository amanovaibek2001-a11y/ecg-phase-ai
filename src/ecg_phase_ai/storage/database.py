"""Opening SQLite connections (WAL, short transactions: TD-02).

Every process (UI, engine, training worker) opens its OWN connection.
Connections are never shared between processes.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from ecg_phase_ai.config import StorageConfig

from .schema import DDL, SCHEMA_VERSION


class StorageError(RuntimeError):
    """A storage operation failed or was rejected."""


def open_database(
    path: str | Path,
    config: StorageConfig | None = None,
    *,
    initialize: bool = True,
) -> sqlite3.Connection:
    """Open a connection with WAL, busy timeout and foreign keys; create the schema if asked."""
    config = config or StorageConfig()
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # isolation_level=None: autocommit; transactions are explicit (write_transaction).
    conn = sqlite3.connect(db_path, timeout=config.busy_timeout_ms / 1000.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {int(config.busy_timeout_ms)}")
    conn.execute("PRAGMA foreign_keys = ON")
    if config.wal_mode:
        mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
        if str(mode).lower() != "wal":
            conn.close()
            raise StorageError(f"could not enable WAL mode (SQLite reports '{mode}')")
        conn.execute("PRAGMA synchronous = NORMAL")
    if initialize:
        initialize_schema(conn)
    return conn


def initialize_schema(conn: sqlite3.Connection) -> None:
    """Create all tables if missing. Safe to call from several processes."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        raise StorageError(
            f"database schema version {version} is newer than supported {SCHEMA_VERSION}"
        )
    conn.executescript(DDL)
    if version < SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Short write transaction: takes the write lock immediately, commits or rolls back."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")
