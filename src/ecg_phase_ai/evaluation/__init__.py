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
from .beat_types import NAMES as BEAT_NAMES
from .beat_types import beat_type_rows, beat_verdict
from .sequence import k_useful, keep_of, restrict, score_windows, training_row, variant_scores, window_labels
from .noise import KINDS as NOISE_KINDS
from .noise import Condition, DropBootstrap, NoiseError, add_noise, conditions, measured_snr_db
from .store import StoreError, discover, flatten_results, model_id_of, store_file
from .label_rules import NORMAL_SYMBOLS, RULES, own_symbols, prevalence, relabel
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
    "NOISE_KINDS",
    "Condition",
    "DropBootstrap",
    "NoiseError",
    "add_noise",
    "conditions",
    "measured_snr_db",
    "k_useful",
    "keep_of",
    "restrict",
    "score_windows",
    "training_row",
    "variant_scores",
    "window_labels",
    "ALL_METHODS",
    "LABEL_FREE",
    "evaluate_held_out",
    "held_out_thresholds",
    "method_threshold",
    "operating_point",
    "NORMAL_SYMBOLS",
    "RULES",
    "prevalence",
    "relabel",
    "own_symbols",
    "BEAT_NAMES",
    "beat_type_rows",
    "beat_verdict",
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
