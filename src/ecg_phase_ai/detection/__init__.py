"""Module 'detection' (see docs/ARCHITECTURE.md, section 3).

Status: thresholds on the anomaly score (Phase 5, step 5.5, TD-43); the state machine with confirmation k of m, hysteresis and the event log (Phase 7, step 7.3, TD-59).
A quality gate (SIGNAL QUALITY ERROR) follows in step 7.4.
"""

from .state_machine import AlarmRecord, Decision, DetectionState, Detector, DetectorParams, LogEntry, finite_scores, run_detector
from .thresholds import (
    Outcome,
    ThresholdError,
    adaptive_ratio,
    apply_threshold,
    best_f1_threshold,
    fixed_threshold,
    mean_std_threshold,
    percentile_threshold,
)

__all__ = ["AlarmRecord", "Decision", "DetectionState", "Detector", "DetectorParams", "LogEntry", "finite_scores", "run_detector", "Outcome", "ThresholdError", "adaptive_ratio", "apply_threshold", "best_f1_threshold", "fixed_threshold", "mean_std_threshold",
           "percentile_threshold"]
