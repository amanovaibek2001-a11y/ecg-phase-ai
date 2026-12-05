"""Repositories needed by Phase 1: UI -> engine commands and the live state snapshot.

Repositories for sessions, events, training runs etc. are added in the phases that use them.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from ecg_phase_ai.utils import utc_now_iso

from .database import StorageError, write_transaction

KNOWN_COMMANDS = frozenset(
    {
        "START",
        "STOP",
        "RESET_SESSION",
        "CALIBRATE",
        "RESET_CALIBRATION",
        "LOAD_MODEL",
        "SET_SOURCE",
        "SET_SOUND",
        "INJECT_ANOMALY",
    }
)


@dataclass(frozen=True)
class Command:
    command_id: int
    created_at: str
    command: str
    payload: dict[str, Any]
    status: str
    finished_at: str | None = None
    error: str | None = None


def _to_command(row: sqlite3.Row, status: str | None = None) -> Command:
    return Command(
        command_id=row["command_id"],
        created_at=row["created_at"],
        command=row["command"],
        payload=json.loads(row["payload_json"]),
        status=status or row["status"],
        finished_at=row["finished_at"],
        error=row["error"],
    )


class CommandRepository:
    """Command queue: the UI enqueues, the engine claims and finishes (each command exactly once)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def enqueue(self, command: str, payload: dict[str, Any] | None = None) -> int:
        if command not in KNOWN_COMMANDS:
            raise StorageError(f"unknown command {command!r}; known: {sorted(KNOWN_COMMANDS)}")
        payload_json = json.dumps(payload or {}, ensure_ascii=False)
        with write_transaction(self._conn):
            cur = self._conn.execute(
                "INSERT INTO commands (created_at, command, payload_json) VALUES (?, ?, ?)",
                (utc_now_iso(), command, payload_json),
            )
            return int(cur.lastrowid)

    def claim_next(self) -> Command | None:
        """Atomically take the oldest pending command (pending -> processing)."""
        with write_transaction(self._conn):
            row = self._conn.execute(
                "SELECT * FROM commands WHERE status = 'pending' ORDER BY command_id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                "UPDATE commands SET status = 'processing' WHERE command_id = ?",
                (row["command_id"],),
            )
        return _to_command(row, status="processing")

    def finish(self, command_id: int, ok: bool, error: str | None = None) -> None:
        status = "done" if ok else "failed"
        with write_transaction(self._conn):
            cur = self._conn.execute(
                "UPDATE commands SET status = ?, finished_at = ?, error = ? "
                "WHERE command_id = ? AND status = 'processing'",
                (status, utc_now_iso(), None if ok else (error or "unspecified error"), command_id),
            )
            if cur.rowcount != 1:
                raise StorageError(f"command {command_id} is not in 'processing' state")

    def get(self, command_id: int) -> Command:
        row = self._conn.execute(
            "SELECT * FROM commands WHERE command_id = ?", (command_id,)
        ).fetchone()
        if row is None:
            raise StorageError(f"command {command_id} not found")
        return _to_command(row)

    def pending_count(self) -> int:
        return int(
            self._conn.execute("SELECT COUNT(*) FROM commands WHERE status = 'pending'").fetchone()[0]
        )


@dataclass(frozen=True)
class LiveState:
    updated_at: str
    state: dict[str, Any]


class LiveStateRepository:
    """Single-row snapshot of the engine state, overwritten by the engine (single writer)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def publish(self, state: dict[str, Any]) -> None:
        state_json = json.dumps(state, ensure_ascii=False)
        with write_transaction(self._conn):
            self._conn.execute(
                "INSERT INTO live_state (id, updated_at, state_json) VALUES (1, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at, "
                "state_json = excluded.state_json",
                (utc_now_iso(), state_json),
            )

    def read(self) -> LiveState | None:
        """Latest snapshot, or None if the engine has never published one."""
        row = self._conn.execute("SELECT updated_at, state_json FROM live_state WHERE id = 1").fetchone()
        if row is None:
            return None
        return LiveState(updated_at=row["updated_at"], state=json.loads(row["state_json"]))
