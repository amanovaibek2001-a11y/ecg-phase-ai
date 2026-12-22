"""Signal sources of the real-time engine (Phase 7, step 7.1; TD-57): the signal arrives in chunks, as from a sensor.

A source gives `Chunk`s of consecutive samples (`start` is the absolute number of the first sample) until the signal ends. `ArraySource` is the one implementation;
`dataset_replay` (a MIT-BIH record), `file_playback` (NPZ or CSV) and `synthetic_live` (the generator) only decide where the array comes from. With pacing on, chunk i is
handed out when its LAST sample would have been taken in real time (divided by the speed), as a device could not give it earlier; a late chunk is counted, never dropped.
The clock and the sleep function are parameters so that tests do not wait. Values are not changed: NaN or infinite samples are passed on (the processing decides, TD-24).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np


class StreamError(ValueError):
    """Wrong source settings, unreadable input, or a ring buffer asked for something it no longer has."""


@dataclass(frozen=True)
class Chunk:
    start: int  # absolute number of the first sample
    samples: np.ndarray  # float64, 1-D, not empty
    fs: float

    @property
    def stop(self) -> int:
        return self.start + len(self.samples)

    @property
    def end_time_s(self) -> float:
        """Stream time of the end of the chunk (when its last sample was taken)."""
        return self.stop / self.fs


def _signal(values, name: str) -> np.ndarray:
    try:
        x = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise StreamError(f"{name}: the signal is not numeric ({exc})") from exc
    if x.ndim != 1:
        raise StreamError(f"{name}: the signal must be one-dimensional, got shape {x.shape}")
    if len(x) == 0:
        raise StreamError(f"{name}: the signal is empty")
    return x


class ArraySource:
    """A signal held in memory, handed out in chunks of `chunk_ms`."""

    def __init__(self, signal, fs: float, chunk_ms: float = 50.0, *, name: str = "array", speed: float = 1.0, paced: bool = True,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        if not np.isfinite(fs) or fs <= 0:
            raise StreamError(f"{name}: the sampling rate must be positive, got {fs}")
        if not np.isfinite(chunk_ms) or chunk_ms <= 0:
            raise StreamError(f"{name}: chunk_ms must be positive, got {chunk_ms}")
        if not np.isfinite(speed) or speed <= 0:
            raise StreamError(f"{name}: the playback speed must be positive, got {speed}")
        self.signal = _signal(signal, name)
        self.fs, self.name, self.speed, self.paced = float(fs), name, float(speed), bool(paced)
        self.chunk_n = max(1, int(round(chunk_ms / 1000.0 * self.fs)))
        self._clock, self._sleep = clock, sleep
        self.reset()

    def reset(self) -> None:
        """Start again from the first sample (a restart of the source; the counters are cleared)."""
        self.position = 0
        self._t0: float | None = None
        self.late_chunks = 0
        self.max_lateness_s = 0.0
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def __len__(self) -> int:
        return len(self.signal)

    @property
    def duration_s(self) -> float:
        return len(self.signal) / self.fs

    @property
    def finished(self) -> bool:
        return self.position >= len(self.signal)

    def read(self) -> Chunk | None:
        """The next chunk, or None at the end of the signal. Waits (when paced) until its last sample would exist."""
        if self.closed:
            raise StreamError(f"{self.name}: the source is closed")
        if self.finished:
            return None
        start = self.position
        stop = min(start + self.chunk_n, len(self.signal))
        if self.paced:
            now = self._clock()
            if self._t0 is None:
                self._t0 = now
            due = self._t0 + (stop / self.fs) / self.speed
            if now < due:
                self._sleep(due - now)
            else:
                late = now - due
                if late > 1e-9:
                    self.late_chunks += 1
                    self.max_lateness_s = max(self.max_lateness_s, late)
        self.position = stop
        return Chunk(start, self.signal[start:stop].copy(), self.fs)

    def __iter__(self) -> Iterator[Chunk]:
        while True:
            c = self.read()
            if c is None:
                return
            yield c


def dataset_replay(directory, record_id: str, channel: str, chunk_ms: float, **kwargs) -> ArraySource:
    """Dataset Replay: a MIT-BIH record (the channel by name, TD-28)."""
    from ..datasets import load_mitbih_record

    rec = load_mitbih_record(directory, record_id, channel)
    return ArraySource(rec.signal, rec.fs, chunk_ms, name=f"mitbih_{record_id}", **kwargs)


def file_playback(path, chunk_ms: float, *, fs: float | None = None, key: str = "signal", **kwargs) -> ArraySource:
    """File Playback: an NPZ (array `key`, sampling rate from `fs` or the array `fs`) or a CSV/TXT with one value per line (`fs` required)."""
    p = Path(path)
    if not p.is_file():
        raise StreamError(f"file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".npz":
        try:
            with np.load(p) as data:
                if key not in data:
                    raise StreamError(f"{p.name}: no array {key!r} (arrays: {', '.join(data.files)})")
                values = data[key]
                if fs is None and "fs" in data:
                    fs = float(data["fs"])
        except (OSError, ValueError) as exc:
            raise StreamError(f"{p.name}: cannot be read ({exc})") from exc
    elif suffix in (".csv", ".txt"):
        try:
            values = np.loadtxt(p, delimiter=",", ndmin=1)
        except ValueError as exc:
            raise StreamError(f"{p.name}: not a column of numbers ({exc})") from exc
    else:
        raise StreamError(f"{p.name}: unknown file type {suffix!r}; use .npz, .csv or .txt")
    if fs is None:
        raise StreamError(f"{p.name}: the sampling rate is unknown, give fs")
    return ArraySource(values, fs, chunk_ms, name=p.name, **kwargs)


def synthetic_live(config, duration_s: float, *, seed: int | None = None, **kwargs) -> ArraySource:
    """Synthetic Live: normal ECG from the generator (configs/generator.yaml), `duration_s` long. Pacing and chunks come from the streaming config unless given."""
    from ..generator import generate_normal_ecg

    sim = generate_normal_ecg(config, duration_s, seed=seed)
    kwargs.setdefault("speed", config.streaming.playback_speed)
    return ArraySource(sim.signal, sim.fs, config.streaming.chunk_ms, name="synthetic_live", **kwargs)
