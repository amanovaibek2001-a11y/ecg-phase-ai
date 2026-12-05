"""Phase 1: SQLite schema, WAL mode, command queue, live state, two-process access."""

import sqlite3
import subprocess
import sys
import threading

import pytest

from ecg_phase_ai.config import StorageConfig
from ecg_phase_ai.storage import (
    KNOWN_COMMANDS,
    SCHEMA_VERSION,
    CommandRepository,
    LiveStateRepository,
    StorageError,
    initialize_schema,
    open_database,
)
from ecg_phase_ai.utils import utc_now_iso

EXPECTED_TABLES = {
    "monitoring_sessions", "anomaly_events", "training_runs", "evaluation_results",
    "models", "performance_measurements", "commands", "live_state",
}


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def conn(db_path):
    connection = open_database(db_path, StorageConfig())
    yield connection
    connection.close()


def table_names(connection):
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {r["name"] for r in rows}


def test_schema_created(conn):
    assert EXPECTED_TABLES <= table_names(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_initialize_is_idempotent(conn):
    initialize_schema(conn)
    initialize_schema(conn)
    assert EXPECTED_TABLES <= table_names(conn)


def test_newer_schema_is_rejected(db_path):
    raw = sqlite3.connect(db_path)
    raw.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    raw.close()
    with pytest.raises(StorageError, match="newer"):
        open_database(db_path, StorageConfig())


def test_wal_mode_enabled(conn):
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"


def test_foreign_keys_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO anomaly_events (event_id, session_id, start_time) VALUES ('e1', 'missing', ?)",
            (utc_now_iso(),),
        )


def test_check_constraint_on_training_status(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO training_runs (run_id, architecture, status) VALUES ('r1', 'ae', 'bogus')")


def test_unknown_command_rejected(conn):
    with pytest.raises(StorageError, match="unknown command"):
        CommandRepository(conn).enqueue("FORMAT_DISK")


def test_command_queue_fifo_and_lifecycle(conn):
    repo = CommandRepository(conn)
    first = repo.enqueue("START", {"source": "synthetic"})
    second = repo.enqueue("STOP")
    assert repo.pending_count() == 2

    claimed = repo.claim_next()
    assert claimed.command_id == first
    assert claimed.command == "START"
    assert claimed.payload == {"source": "synthetic"}
    assert claimed.status == "processing"

    repo.finish(first, ok=True)
    assert repo.get(first).status == "done"
    assert repo.get(first).finished_at is not None

    claimed = repo.claim_next()
    assert claimed.command_id == second
    repo.finish(second, ok=False, error="engine not running")
    assert repo.get(second).status == "failed"
    assert repo.get(second).error == "engine not running"

    assert repo.claim_next() is None


def test_finish_requires_processing_state(conn):
    repo = CommandRepository(conn)
    cid = repo.enqueue("START")
    with pytest.raises(StorageError, match="not in 'processing'"):
        repo.finish(cid, ok=True)


def test_live_state_publish_and_read(conn):
    repo = LiveStateRepository(conn)
    assert repo.read() is None
    repo.publish({"counter": 1})
    repo.publish({"counter": 2, "note": "привет"})
    snapshot = repo.read()
    assert snapshot.state == {"counter": 2, "note": "привет"}
    assert conn.execute("SELECT COUNT(*) FROM live_state").fetchone()[0] == 1


def test_each_command_claimed_exactly_once_by_concurrent_workers(db_path):
    setup = open_database(db_path, StorageConfig())
    total = 100
    repo = CommandRepository(setup)
    for i in range(total):
        repo.enqueue("SET_SOUND", {"i": i})
    setup.close()

    claimed_ids: list[int] = []
    lock = threading.Lock()

    def worker():
        connection = open_database(db_path, StorageConfig())
        worker_repo = CommandRepository(connection)
        while True:
            command = worker_repo.claim_next()
            if command is None:
                break
            with lock:
                claimed_ids.append(command.command_id)
        connection.close()

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert len(claimed_ids) == total
    assert len(set(claimed_ids)) == total


CHILD_SCRIPT = r"""
import sys
from ecg_phase_ai.config import StorageConfig
from ecg_phase_ai.storage import open_database, CommandRepository

conn = open_database(sys.argv[1], StorageConfig())
repo = CommandRepository(conn)
for i in range(int(sys.argv[2])):
    repo.enqueue("SET_SOUND", {"i": i})
conn.close()
"""


def test_two_processes_write_concurrently_without_lock_errors(db_path):
    """A second Python process and this one write at the same time (R-11)."""
    n = 150
    open_database(db_path, StorageConfig()).close()

    child = subprocess.Popen(
        [sys.executable, "-c", CHILD_SCRIPT, str(db_path), str(n)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    connection = open_database(db_path, StorageConfig())
    live = LiveStateRepository(connection)
    for i in range(n):
        live.publish({"counter": i})

    _, stderr = child.communicate(timeout=120)
    assert child.returncode == 0, stderr

    commands = CommandRepository(connection)
    assert commands.pending_count() == n
    assert live.read().state == {"counter": n - 1}
    connection.close()


def test_known_commands_match_architecture():
    assert {"START", "STOP", "CALIBRATE", "INJECT_ANOMALY"} <= KNOWN_COMMANDS
