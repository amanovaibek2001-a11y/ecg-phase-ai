"""Dropout of R-peak detection (step 3.6, TD-32): a stretch longer than `gap_max_s` without any detected beat.

This is the only quality check taken from the R peaks. Irregular RR and changes of the QRS amplitude are pathologies the model must find, so
they are never quality flags (METHODOLOGY 5.4). A long stretch without any beat is different: it is either a lost signal or
a detector that has lost the signal, and in both cases the model has nothing to judge.

    gaps       closed gaps: reported when the next beat is decided (end - start > gap_max_s)
    open       True while the time since the last beat already exceeds gap_max_s (evaluated at the end of every chunk)

The stream start counts as a beat at sample 0, so a stream that never produces a beat becomes an open gap after gap_max_s. A late beat
(the detector decides about 0.1-0.2 s after R, rarely up to about 2 s) can end an open gap that was not a gap by the positions of the beats
(end - start <= gap_max_s): then `open` returns to False and no closed gap is reported. The closed gaps depend only on the beats, so they do not
depend on how the stream is cut into chunks; `open` is a function of the position of the stream.
"""

from __future__ import annotations

from dataclasses import dataclass

from ecg_phase_ai.config import RPeakConfig
from ecg_phase_ai.preprocessing import PreprocessingError

from .rpeak import RPeak


@dataclass(frozen=True)
class RPeakGap:
    start: int  # sample of the last beat before the gap (0 at the start of the stream)
    end: int  # sample of the first beat after the gap
    decided_at: int  # sample at which that beat was decided: the gap is known from here

    def duration_s(self, fs: float) -> float:
        return (self.end - self.start) / fs


class GapMonitor:
    """Streaming monitor: `process(beats, total_samples)` returns the gaps closed by these beats."""

    def __init__(self, config: RPeakConfig, fs: float) -> None:
        if not (fs > 0):
            raise PreprocessingError(f"sampling rate must be positive, got {fs!r}")
        self.fs = float(fs)
        self.limit = int(round(config.gap_max_s * fs))
        self.reset()

    def reset(self) -> None:
        self._last = 0
        self.open = False

    def process(self, beats: list[RPeak], total_samples: int) -> list[RPeakGap]:
        closed = []
        for beat in beats:
            if beat.sample < self._last:
                raise PreprocessingError("beats must be in increasing order of position")
            if beat.sample - self._last > self.limit:
                closed.append(RPeakGap(self._last, beat.sample, beat.detected_at))
            self._last = beat.sample
        self.open = total_samples - self._last > self.limit
        return closed
