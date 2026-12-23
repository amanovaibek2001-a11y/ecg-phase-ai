"""The detection state machine (Phase 7, step 7.3; TD-59): scores of cycles in, states, alarms and an event log out.

    score of a cycle -> suspicious if score >= T -> k suspicious among the last m cycles = ALARM -> after the alarm, `hysteresis_cycles` normal cycles in a row re-arm it

The alarm rule is THE SAME as the offline one of the event-level evaluation (`evaluation.events.raise_alarms`, TD-46): the same k, m and hysteresis, applied cycle by cycle as the cycles come.
The tests compare both on random sequences; they must give identical alarms. The only thing that is new is the state shown to the user and the log.

STATES (SRS 10.3, ARCHITECTURE section 7), as far as step 7.3 goes:
* CALIBRATION   - no threshold yet: the engine warms up, or (calibrated threshold) the first `calibration_cycles` cycles are being collected. No cycle is judged.
* NORMAL        - no suspicious cycle among the last m.
* WARNING       - at least one suspicious cycle among the last m, the alarm is not confirmed (fewer than k). There is no separate, lower warning threshold: there is no basis
                  for its value on the validation data (SRS 9.7), so none is invented.
* ANOMALY       - the alarm is confirmed (k of m); it lasts until `hysteresis_cycles` normal cycles in a row.
* MODEL ERROR   - a cycle that could be scored got a score that is not a finite number. The cycle is not judged; the state ends with the next finite score.
SIGNAL QUALITY ERROR (a quality gate in the stream) is step 7.4, not here. A cycle that cannot be scored (`scorable` is False: its window does not fit in the stream, or its features are not
covered) is skipped and counted; it is neither normal nor suspicious.

THRESHOLD, two ways (TD-43, TD-48; chosen by `calibration_cycles`):
* fixed (0): `threshold` is used from the first judged cycle. In a system for a user it comes from the validation records (percentile of the clean normal scores).
* calibrated (N > 0): `threshold` is the reference one of the validation records; the first N finite scores of the stream give the ratio
  median(first N) / `reference_median`, kept within the configured limits (`adaptive_ratio`), and the threshold becomes reference * ratio. These N cycles are not judged
  (CALIBRATION), so an event inside them cannot be detected. The first N cycles may contain pathology; the median is the guard, and that is a risk, not a proof.
Nothing here is trained or tuned; no label is used.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ecg_phase_ai.config import ThresholdConfig

from .thresholds import ThresholdError, adaptive_ratio


class DetectionState(str, Enum):
    CALIBRATION = "CALIBRATION"
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    ANOMALY = "ANOMALY"
    MODEL_ERROR = "MODEL ERROR"


@dataclass(frozen=True)
class DetectorParams:
    threshold: float  # the threshold (fixed mode) or the reference threshold (calibrated mode), in the units of the score
    confirm_k: int = 2
    confirm_m: int = 3
    hysteresis_cycles: int = 3
    calibration_cycles: int = 0  # 0: fixed threshold; N > 0: calibrate on the first N finite scores
    reference_median: float = float("nan")  # median of the clean normal validation scores; needed when calibration_cycles > 0
    thresholds: ThresholdConfig = ThresholdConfig()  # limits of the ratio (adaptive_min_ratio, adaptive_max_ratio)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.threshold) and self.threshold > 0):
            raise ThresholdError(f"the threshold must be a positive number, got {self.threshold}")
        if not (1 <= self.confirm_k <= self.confirm_m) or self.hysteresis_cycles < 1:
            raise ThresholdError("need 1 <= k <= m and hysteresis_cycles >= 1")
        if self.calibration_cycles < 0 or (0 < self.calibration_cycles < 5):
            raise ThresholdError("calibration_cycles must be 0 (fixed threshold) or at least 5")
        if self.calibration_cycles > 0 and not (math.isfinite(self.reference_median) and self.reference_median > 0):
            raise ThresholdError("a calibrated threshold needs a positive reference_median")

    @classmethod
    def from_config(cls, config, threshold: float, *, calibrate: bool = False, reference_median: float = float("nan")) -> "DetectorParams":
        """k, m and the hysteresis are those of the event-level evaluation (configs/evaluation.yaml, TD-46); N is `thresholds.adaptive_cycles` (configs/thresholds.yaml)."""
        ev = config.evaluation
        return cls(threshold, ev.confirm_k, ev.confirm_m, ev.hysteresis_cycles, config.thresholds.adaptive_cycles if calibrate else 0, reference_median, config.thresholds)


@dataclass(frozen=True)
class Decision:
    index: int  # number of the cycle in the stream
    r_sample: int
    known_at: int  # sample from which the cycle is known
    score: float
    state: DetectionState  # the state after this cycle
    suspicious: bool | None  # None if the cycle was not judged (calibration, model error)
    threshold: float  # NaN during calibration


@dataclass(frozen=True)
class AlarmRecord:
    cycle_index: int
    raised_at_sample: int  # the cycle that confirms the alarm is known from this sample
    onset_r_sample: int  # R of the earliest suspicious cycle among the last m
    score: float
    threshold: float


@dataclass(frozen=True)
class LogEntry:
    seq: int
    cycle_index: int
    at_sample: int  # known_at of the cycle that caused the change
    from_state: DetectionState
    to_state: DetectionState
    reason: str
    score: float
    threshold: float


class Detector:
    """Feed it the `CycleScore`s of `StreamingScorer` in order (any object with index, r_sample, score, scorable, known_at is accepted)."""

    def __init__(self, params: DetectorParams):
        self.params = params
        self.reset()

    def reset(self) -> None:
        p = self.params
        self.state = DetectionState.CALIBRATION
        self.threshold = float("nan") if p.calibration_cycles > 0 else p.threshold
        self.ratio = float("nan")
        self.log: list[LogEntry] = []
        self.alarms: list[AlarmRecord] = []
        self.n_skipped = 0  # cycles that could not be scored
        self.n_judged = 0
        self.calibration_done_at: int | None = None  # known_at of the cycle that completed the calibration
        self._calib: list[float] = []
        self._flags: deque[bool] = deque(maxlen=p.confirm_m)
        self._r_in_window: deque[int] = deque(maxlen=p.confirm_m)
        self._quiet = 0
        self._armed = True
        self._before_error = DetectionState.CALIBRATION

    # ---- the interface ----------------------------------------------------------------------------------------------------------------------------
    def feed(self, cycles) -> list[Decision]:
        return [d for d in (self.feed_one(c) for c in cycles) if d is not None]

    def feed_one(self, c) -> Decision | None:
        """The decision for one cycle, or None if the cycle could not be scored (skipped and counted)."""
        if not c.scorable:
            self.n_skipped += 1
            return None
        score = float(c.score)
        if not math.isfinite(score):
            self._set(DetectionState.MODEL_ERROR, c, "the score is not a finite number")
            return Decision(c.index, c.r_sample, c.known_at, score, self.state, None, self.threshold)
        if self.state is DetectionState.MODEL_ERROR:  # the error ends with the first finite score
            self.state = self._before_error
            self.log.append(LogEntry(len(self.log), c.index, c.known_at, DetectionState.MODEL_ERROR, self.state, "a finite score again", score, self.threshold))
        if math.isnan(self.threshold):  # calibrating
            self._calib.append(score)
            if len(self._calib) < self.params.calibration_cycles:
                return Decision(c.index, c.r_sample, c.known_at, score, self.state, None, self.threshold)
            self.ratio = adaptive_ratio(self._calib, self.params.reference_median, self.params.thresholds)
            self.threshold = self.params.threshold * self.ratio
            self.calibration_done_at = c.known_at
            self._set(DetectionState.NORMAL, c, f"calibration complete: ratio {self.ratio:.3f}, threshold {self.threshold:.4g}")
            return Decision(c.index, c.r_sample, c.known_at, score, self.state, None, self.threshold)
        if self.state is DetectionState.CALIBRATION:  # fixed threshold: the first scored cycle ends the warm-up
            self._set(DetectionState.NORMAL, c, "first scored cycle (fixed threshold)")
        return self._judge(c, score)

    # ---- one cycle --------------------------------------------------------------------------------------------------------------------------------
    def _judge(self, c, score: float) -> Decision:
        p = self.params
        suspicious = score >= self.threshold
        self.n_judged += 1
        self._flags.append(suspicious)
        self._r_in_window.append(int(c.r_sample))
        self._quiet = 0 if suspicious else self._quiet + 1
        reason = "suspicious cycle" if suspicious else "no suspicious cycle among the last m"
        if not self._armed:  # as `raise_alarms`: the cycle that re-arms is not itself judged for an alarm
            if self._quiet >= p.hysteresis_cycles:
                self._armed = True
                self._set(self._level(), c, f"alarm cleared: {p.hysteresis_cycles} normal cycles in a row", score)
            return Decision(c.index, c.r_sample, c.known_at, score, self.state, suspicious, self.threshold)
        if sum(self._flags) >= p.confirm_k:
            flags = list(self._flags)
            onset = self._r_in_window[flags.index(True)]
            self.alarms.append(AlarmRecord(c.index, int(c.known_at), int(onset), score, self.threshold))
            self._armed, self._quiet = False, 0
            self._set(DetectionState.ANOMALY, c, f"alarm confirmed: {sum(flags)} of the last {len(flags)} cycles suspicious", score)
        else:
            self._set(self._level(), c, reason, score)
        return Decision(c.index, c.r_sample, c.known_at, score, self.state, suspicious, self.threshold)

    def _level(self) -> DetectionState:
        return DetectionState.WARNING if any(self._flags) else DetectionState.NORMAL

    def _set(self, new: DetectionState, c, reason: str, score: float | None = None) -> None:
        if new is self.state:
            return
        if new is DetectionState.MODEL_ERROR:
            self._before_error = self.state
        self.log.append(LogEntry(len(self.log), c.index, c.known_at, self.state, new, reason, float(c.score) if score is None else score, self.threshold))
        self.state = new

    def summary(self) -> dict:
        return {"state": self.state.value, "judged": self.n_judged, "skipped": self.n_skipped, "alarms": len(self.alarms), "transitions": len(self.log),
                "threshold": self.threshold, "ratio": self.ratio}


def run_detector(params: DetectorParams, cycles) -> Detector:
    """A detector that has been fed `cycles` (in order)."""
    d = Detector(params)
    d.feed(cycles)
    return d


def finite_scores(cycles) -> np.ndarray:
    return np.array([float(c.score) for c in cycles if c.scorable and math.isfinite(float(c.score))])
