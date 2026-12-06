"""Technical prototype (TD-17): a REAL second process, real commands, real snapshots."""

import subprocess
import sys
import time
from pathlib import Path

import pytest

from ecg_phase_ai.config import StorageConfig
from ecg_phase_ai.storage import CommandRepository, LiveStateRepository, open_database

ENGINE = Path(__file__).resolve().parents[2] / "scripts" / "prototype_engine.py"
FS = 360.0


def start_engine(db_path, *extra):
    return subprocess.Popen(
        [sys.executable, str(ENGINE), "--db", str(db_path), "--publish-ms", "100", "--max-runtime-s", "120", *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def stop_engine(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def wait_for(predicate, proc, timeout=20.0, what="condition"):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        value = predicate()
        if value:
            return value
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            pytest.fail(f"engine exited early while waiting for {what}: code={proc.returncode}\n{out}")
        time.sleep(0.05)
    pytest.fail(f"timeout while waiting for {what}")


def test_engine_start_stop_and_unsupported_command(tmp_path):
    db = tmp_path / "proto.db"
    proc = start_engine(db)
    try:
        conn = open_database(db, StorageConfig())
        commands = CommandRepository(conn)
        live = LiveStateRepository(conn)

        state = wait_for(lambda: (s := live.read()) and s.state, proc, what="first snapshot").copy()
        assert state["lifecycle"] == "STOPPED"
        assert state["samples_generated"] == 0
        assert state["signal_kind"] == "TEST SINE (not ECG)"

        start_id = commands.enqueue("START")
        wait_for(lambda: live.read().state["lifecycle"] == "RUNNING", proc, what="RUNNING")
        assert commands.get(start_id).status == "done"

        # pacing: generated samples follow wall-clock time (tolerance is loose on purpose)
        a = live.read().state["samples_generated"]
        t0 = time.perf_counter()
        time.sleep(2.0)
        b = live.read().state["samples_generated"]
        dt = time.perf_counter() - t0
        rate = (b - a) / dt
        assert 0.75 * FS <= rate <= 1.25 * FS, f"measured {rate:.0f} samples/s, expected about {FS:.0f}"

        stop_id = commands.enqueue("STOP")
        wait_for(lambda: live.read().state["lifecycle"] == "STOPPED", proc, what="STOPPED")
        assert commands.get(stop_id).status == "done"
        frozen = live.read().state["samples_generated"]
        time.sleep(1.0)
        assert live.read().state["samples_generated"] == frozen

        unsupported = commands.enqueue("CALIBRATE")
        wait_for(lambda: commands.get(unsupported).status == "failed", proc, what="rejected command")
        assert "not supported" in commands.get(unsupported).error

        reset_id = commands.enqueue("RESET_SESSION")
        wait_for(lambda: commands.get(reset_id).status == "done", proc, what="reset")
        wait_for(lambda: live.read().state["samples_generated"] == 0, proc, what="counter reset")

        seqs = []
        for _ in range(3):
            seqs.append(live.read().state["snapshot_seq"])
            time.sleep(0.3)
        assert seqs == sorted(seqs) and seqs[0] < seqs[-1]
        conn.close()
    finally:
        stop_engine(proc)


def test_second_engine_on_same_database_is_refused(tmp_path):
    db = tmp_path / "proto.db"
    first = start_engine(db)
    try:
        conn = open_database(db, StorageConfig())
        live = LiveStateRepository(conn)
        wait_for(lambda: live.read(), first, what="first snapshot")
        second = start_engine(db)
        try:
            second.wait(timeout=20)
        finally:
            stop_engine(second)
        assert second.returncode == 2
        assert first.poll() is None
        conn.close()
    finally:
        stop_engine(first)
