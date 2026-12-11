"""Module 'evaluation' (see docs/ARCHITECTURE.md, section 3).

Phase 6, step 6.1 (TD-45): metrics on cycles and bootstrap confidence intervals by record.
Step 6.2 (TD-46): events, alarms with confirmation k of m, matching with tolerances, false alarms per hour, detection latency.
"""

from .events import (
    Alarm,
    Event,
    RecordEvents,
    bootstrap_event_summary,
    evaluate_record_events,
    events_from_cycles,
    pool_events,
    raise_alarms,
)
from .experiments import ScoredRecord, align, compare_pair, score_record, seed_verdict, spread
from .threshold_selection import ALL_METHODS, LABEL_FREE, evaluate_held_out, held_out_thresholds, method_threshold, operating_point, select_method
from .transfer import calibrated_pair, calibration_rows, calibration_threshold, score_recentred, split_calibration
from .metrics import (
    BootstrapResult,
    EvaluationError,
    bootstrap_by_record,
    cycle_metrics,
    f1_at,
    paired_bootstrap_difference,
    pr_auc,
    per_record_metrics,
    recall_at,
    roc_auc,
)

__all__ = [
    "ALL_METHODS",
    "LABEL_FREE",
    "evaluate_held_out",
    "held_out_thresholds",
    "method_threshold",
    "operating_point",
    "calibrated_pair",
    "calibration_rows",
    "calibration_threshold",
    "score_recentred",
    "split_calibration",
    "select_method",
    "ScoredRecord",
    "align",
    "compare_pair",
    "score_record",
    "seed_verdict",
    "spread",
    "Alarm",
    "Event",
    "RecordEvents",
    "bootstrap_event_summary",
    "evaluate_record_events",
    "events_from_cycles",
    "pool_events",
    "raise_alarms",
    "BootstrapResult",
    "EvaluationError",
    "bootstrap_by_record",
    "cycle_metrics",
    "f1_at",
    "paired_bootstrap_difference",
    "per_record_metrics",
    "pr_auc",
    "recall_at",
    "roc_auc",
]
