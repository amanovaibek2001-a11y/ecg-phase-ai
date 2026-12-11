"""Module 'detection' (see docs/ARCHITECTURE.md, section 3).

Status: thresholds on the anomaly score (Phase 5, step 5.5, TD-43). The state machine, confirmation and hysteresis follow in Phase 7.
"""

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

__all__ = ["Outcome", "ThresholdError", "adaptive_ratio", "apply_threshold", "best_f1_threshold", "fixed_threshold", "mean_std_threshold",
           "percentile_threshold"]
