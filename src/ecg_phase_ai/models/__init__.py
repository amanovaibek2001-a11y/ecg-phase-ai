"""Module 'models': anomaly models (see docs/ARCHITECTURE.md, section 3).

Status: metadata and checked loading (step 5.6, TD-44); classical baselines (Phase 5, step 5.2, TD-40) and the Dense autoencoder (step 5.3, TD-41; needs PyTorch, import
`ecg_phase_ai.models.autoencoder` explicitly). The Conv autoencoder follows in step 5.4.
"""

from .base import AnomalyModel, ModelError, Standardizer, design_matrix, signal_columns, stack, usable_rows
from .metadata import compatibility_problems, read_metadata, read_thresholds, write_selected_method, write_thresholds
from .registry import load_model_checked
from .baselines import IsolationForestModel, PcaReconstruction, RuleBaseline, load_model, reference_rr, save_model

__all__ = [
    "AnomalyModel", "IsolationForestModel", "ModelError", "PcaReconstruction", "RuleBaseline", "Standardizer", "design_matrix", "load_model",
    "compatibility_problems", "load_model_checked", "read_metadata", "read_thresholds", "reference_rr", "save_model", "write_selected_method", "write_thresholds", "signal_columns", "stack", "usable_rows",
]
