"""Module 'features': input of the models (cycle window, RR, phase features) (see docs/ARCHITECTURE.md, section 3).

Status: cycle sets (Phase 5, step 5.1, TD-39). The scaling of the features is fitted in the training step (5.3).
"""

from .cycle_sets import (
    INPUT_VARIANTS,
    LABEL_ARTIFACT,
    LABEL_NAMES,
    LABEL_NONE,
    LABEL_NORMAL,
    LABEL_PATHOLOGY,
    CycleSet,
    CycleSetError,
    ModelInput,
    assemble_input,
    beat_symbols_near,
    build_cycle_set,
    check_features_match,
    context_indices,
    load_cycle_set,
    mitbih_labeler,
    mitbih_window_labels,
    normal_train_mask,
    ready_at,
    save_cycle_set,
    synthetic_labeler,
    synthetic_window_labels,
)

__all__ = [
    "INPUT_VARIANTS", "LABEL_ARTIFACT", "LABEL_NAMES", "LABEL_NONE", "LABEL_NORMAL", "LABEL_PATHOLOGY", "CycleSet", "CycleSetError",
    "ModelInput", "assemble_input", "beat_symbols_near", "build_cycle_set", "check_features_match", "context_indices", "load_cycle_set",
    "mitbih_labeler", "mitbih_window_labels", "normal_train_mask", "ready_at", "save_cycle_set", "synthetic_labeler", "synthetic_window_labels",
]
