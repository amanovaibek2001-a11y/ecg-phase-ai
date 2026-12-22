"""Ring buffer of the real-time engine (Phase 7, step 7.1; TD-57): a fixed-length tape of the latest samples, addressed by ABSOLUTE sample number.

New samples overwrite the oldest. One reader takes the samples it has not seen (`read_new`); if it is so slow that the buffer overwrites samples it has not read, they are
counted in `lost` (never hidden) and the reader continues from the oldest sample left. Chunks must follow each other without a gap or overlap (a source error is raised, not repaired).
"""

from __future__ import annotations

import numpy as np

from .sources import Chunk, StreamError


class RingBuffer:
    def __init__(self, capacity_n: int):
        if not isinstance(capacity_n, (int, np.integer)) or isinstance(capacity_n, bool) or capacity_n < 1:
            raise StreamError(f"the capacity must be a whole number of samples >= 1, got {capacity_n!r}")
        self.capacity = int(capacity_n)
        self.reset()

    @classmethod
    def for_seconds(cls, seconds: float, fs: float) -> "RingBuffer":
        if not np.isfinite(seconds) or seconds <= 0 or not np.isfinite(fs) or fs <= 0:
            raise StreamError("the length in seconds and the sampling rate must be positive")
        return cls(max(1, int(round(seconds * fs))))

    def reset(self) -> None:
        self._buf = np.zeros(self.capacity, dtype=np.float64)
        self.total = 0  # samples written so far = the absolute number of the next sample
        self.consumed = 0  # absolute number of the next sample the reader has not taken
        self.lost = 0  # samples overwritten before the reader took them

    @property
    def oldest(self) -> int:
        """Absolute number of the oldest sample still in the buffer."""
        return max(0, self.total - self.capacity)

    @property
    def fill_ratio(self) -> float:
        return min(self.total, self.capacity) / self.capacity

    @property
    def unread(self) -> int:
        return self.total - self.consumed

    def push(self, chunk: Chunk) -> None:
        x = chunk.samples
        if chunk.start != self.total:
            raise StreamError(f"the chunk starts at sample {chunk.start}, but {self.total} was expected (a gap or an overlap)")
        n = len(x)
        if n == 0:
            raise StreamError("an empty chunk")
        if n >= self.capacity:  # only the last `capacity` samples can stay
            self._buf[:] = np.roll(x[-self.capacity:], (self.total + n) % self.capacity)
        else:
            i = self.total % self.capacity
            first = min(n, self.capacity - i)
            self._buf[i:i + first] = x[:first]
            self._buf[:n - first] = x[first:]
        self.total += n
        if self.consumed < self.oldest:
            self.lost += self.oldest - self.consumed
            self.consumed = self.oldest

    def window(self, start: int, stop: int) -> np.ndarray:
        """Samples `start` .. `stop - 1` (absolute numbers) as a copy; StreamError if any is not in the buffer (not yet written, or already overwritten)."""
        if stop <= start:
            raise StreamError(f"empty window {start}..{stop}")
        if start < self.oldest:
            raise StreamError(f"samples before {self.oldest} were overwritten (asked from {start})")
        if stop > self.total:
            raise StreamError(f"samples after {self.total} do not exist yet (asked up to {stop})")
        idx = np.arange(start, stop) % self.capacity
        return self._buf[idx].copy()

    def latest(self, n: int) -> np.ndarray:
        """The last `n` samples (fewer if less has arrived)."""
        n = min(int(n), self.total, self.capacity)
        if n < 1:
            return np.zeros(0)
        return self.window(self.total - n, self.total)

    def read_new(self) -> tuple[int, np.ndarray]:
        """(absolute number of the first sample, the samples) the reader has not taken yet; empty if none. The reader moves on."""
        start = self.consumed
        if self.unread == 0:
            return start, np.zeros(0)
        data = self.window(start, self.total)
        self.consumed = self.total
        return start, data
