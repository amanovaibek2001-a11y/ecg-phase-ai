"""Cardiac cycles and RR intervals from detected R peaks (SRS 8.2, TD-30).

The boundary between two neighbouring beats is the middle of the interval between their R peaks, so the cycle of
beat k is [mid(R[k-1], R[k]), mid(R[k], R[k+1])) and contains R[k]. The generator marks its cycles in the same way
(`beat_bounds_s`: the phase theta = +-pi lies in the middle of two R peaks), so detected cycles can be compared
with the truth of the synthetic data.

A cycle needs both neighbours, so it becomes known only when the next beat has been decided: `complete_at` is the
decision sample of that next beat. This delay is about one RR interval plus the delay of the R-peak detector and is
a part of the detection latency. The first and the last beat of a stream have only one neighbour and give no cycle.

Beats must come in increasing order of position (the detector guarantees this: it accepts a beat only when it is
at least one refractory period after the previous one); a violation raises an error instead of silent wrong cycles.
"""

from __future__ import annotations

from dataclasses import dataclass

from ecg_phase_ai.preprocessing import PreprocessingError

from .rpeak import RPeak


def midpoint(a: int, b: int) -> int:
    """Boundary between two beats (integer sample index, rounded up). The same rule is used for both cycles that share it."""
    return (int(a) + int(b) + 1) // 2


@dataclass(frozen=True)
class Cycle:
    """One cardiac cycle: samples [start, end), with the R peak at `r_sample`. All values are absolute sample indices."""

    index: int  # number of the beat among the beats of the stream (0 = first beat)
    r_sample: int
    start: int
    end: int
    rr_prev: int  # R[k] - R[k-1], samples
    rr_next: int  # R[k+1] - R[k], samples
    detected_at: int  # decision sample of the R peak of this cycle
    complete_at: int  # decision sample of the next beat: the cycle is known from here on


class CycleBuilder:
    """Streaming: `process(beats)` takes the beats decided in one step and returns the cycles completed by them."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._count = 0  # beats seen
        self._prev: RPeak | None = None  # beat k-1 (before the current one)
        self._cur: RPeak | None = None  # beat k (its cycle waits for the next beat)

    @property
    def beats_seen(self) -> int:
        return self._count

    def process(self, beats) -> list[Cycle]:
        cycles: list[Cycle] = []
        for beat in beats:
            if self._cur is not None and beat.sample <= self._cur.sample:
                raise PreprocessingError(f"beats must come in increasing order of position: {beat.sample} after {self._cur.sample}")
            if self._prev is not None and self._cur is not None:
                cycles.append(
                    Cycle(
                        index=self._count - 1,
                        r_sample=self._cur.sample,
                        start=midpoint(self._prev.sample, self._cur.sample),
                        end=midpoint(self._cur.sample, beat.sample),
                        rr_prev=self._cur.sample - self._prev.sample,
                        rr_next=beat.sample - self._cur.sample,
                        detected_at=self._cur.detected_at,
                        complete_at=beat.detected_at,
                    )
                )
            self._prev, self._cur = self._cur, beat
            self._count += 1
        return cycles
