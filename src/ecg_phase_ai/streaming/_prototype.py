"""TEMPORARY technical prototype of the engine process (TD-17).

Purpose: check the UI <-> engine link (separate process, SQLite WAL, command queue,
live snapshot) BEFORE the real modules are built. It will be replaced in Phase 7.

The signal produced here is a TEST SINE WAVE, NOT an ECG. There is no medical logic,
no model and no detection: nothing here imitates a research result.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import psutil

from ecg_phase_ai.config import AppConfig
from ecg_phase_ai.storage import CommandRepository, LiveStateRepository, open_database
from ecg_phase_ai.utils import utc_now_iso

SIGNAL_KIND = "TEST SINE (not ECG)"
TEST_SIGNAL_HZ = 1.2
WINDOW_S = 5.0
UNSUPPORTED = "not supported in the technical prototype"


class EngineAlreadyRunning(RuntimeError):
    """Another engine process is already publishing into this database."""


def decimate(values: list[float], max_points: int) -> tuple[list[float], int]:
    """Keep every `stride`-th value so that at most `max_points` remain. Returns (values, stride)."""
    if max_points < 1:
        raise ValueError("max_points must be >= 1")
    stride = max(1, math.ceil(len(values) / max_points))
    return values[::stride], stride


def snapshot_age_seconds(updated_at: str) -> float:
    """Seconds since a snapshot timestamp (ISO-8601 UTC)."""
    updated = datetime.fromisoformat(updated_at)
    return (datetime.now(timezone.utc) - updated).total_seconds()


def run_engine(
    db_path: str | Path,
    config: AppConfig,
    *,
    publish_interval_s: float | None = None,
    stop_event: threading.Event | None = None,
    max_runtime_s: float | None = None,
    log: Callable[[str], None] = print,
) -> None:
    fs = config.signal.sampling_rate_hz
    speed = config.streaming.playback_speed
    tick_s = config.streaming.chunk_ms / 1000.0
    publish_s = publish_interval_s or config.ui.refresh_interval_ms / 1000.0
    pid = os.getpid()

    conn = open_database(db_path, config.storage)
    commands = CommandRepository(conn)
    live = LiveStateRepository(conn)

    previous = live.read()
    if previous is not None:
        other = previous.state.get("engine_pid")
        fresh = snapshot_age_seconds(previous.updated_at) < max(3.0, 4 * publish_s)
        if other and other != pid and fresh and psutil.pid_exists(other) and not previous.state.get("engine_exiting"):
            conn.close()
            raise EngineAlreadyRunning(f"engine pid {other} is already running on this database")

    started_at = utc_now_iso()
    lifecycle = "STOPPED"
    n_generated = 0
    t_origin = 0.0
    buffer: deque[float] = deque(maxlen=int(fs * WINDOW_S))
    seq = 0

    def publish(exiting: bool = False) -> None:
        nonlocal seq
        seq += 1
        wave, stride = decimate(list(buffer), config.ui.max_plot_points)
        live.publish(
            {
                "engine_pid": pid,
                "engine_started_at": started_at,
                "engine_exiting": exiting,
                "lifecycle": lifecycle,
                "signal_kind": SIGNAL_KIND,
                "sampling_rate_hz": fs,
                "samples_generated": n_generated,
                "snapshot_seq": seq,
                "waveform": [round(float(x), 4) for x in wave],
                "waveform_dt_s": stride / fs,
            }
        )

    log(f"[engine] pid={pid} db={db_path} publish={publish_s}s tick={tick_s}s signal={SIGNAL_KIND}")
    t_start = time.perf_counter()
    next_publish = 0.0
    try:
        while not (stop_event and stop_event.is_set()):
            t_loop = time.perf_counter()
            if max_runtime_s is not None and t_loop - t_start > max_runtime_s:
                break

            while (command := commands.claim_next()) is not None:
                if command.command == "START":
                    if lifecycle != "RUNNING":
                        lifecycle = "RUNNING"
                        t_origin = t_loop - n_generated / (fs * speed)
                    commands.finish(command.command_id, ok=True)
                elif command.command == "STOP":
                    lifecycle = "STOPPED"
                    commands.finish(command.command_id, ok=True)
                elif command.command == "RESET_SESSION":
                    n_generated = 0
                    buffer.clear()
                    t_origin = t_loop
                    commands.finish(command.command_id, ok=True)
                else:
                    commands.finish(command.command_id, ok=False, error=UNSUPPORTED)
                log(f"[engine] command {command.command} -> lifecycle={lifecycle}")
                next_publish = 0.0  # show the effect of a command immediately

            if lifecycle == "RUNNING":
                target = int((t_loop - t_origin) * fs * speed)
                if target > n_generated:
                    idx = np.arange(n_generated, target)
                    buffer.extend(np.sin(2.0 * np.pi * TEST_SIGNAL_HZ * idx / fs).tolist())
                    n_generated = target

            if t_loop >= next_publish:
                publish()
                next_publish = t_loop + publish_s

            sleep_s = tick_s - (time.perf_counter() - t_loop)
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        lifecycle = "STOPPED"
        try:
            publish(exiting=True)
        finally:
            conn.close()
        log("[engine] exited")
