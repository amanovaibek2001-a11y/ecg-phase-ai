"""One way to load a saved model of any kind, with the compatibility check (Phase 5, step 5.6, TD-44; SRS 27.4)."""

from __future__ import annotations

from pathlib import Path

from ecg_phase_ai.config import AppConfig

from .base import AnomalyModel, ModelError
from .baselines import load_model
from .metadata import compatibility_problems, read_metadata


def load_model_checked(stem, config: AppConfig) -> AnomalyModel:
    """Load a baseline (`<stem>.joblib`) or an autoencoder (`<stem>.pt`); refuse it when it was trained for another input than the current
    configuration produces (the message lists every difference) or when its libraries differ (checked by the loaders)."""
    stem = Path(stem)
    problems = compatibility_problems(read_metadata(stem), config)
    if problems:
        raise ModelError(f"the model {stem.name} does not fit the current configuration:\n  - " + "\n  - ".join(problems))
    if stem.with_suffix(".pt").exists():
        from .autoencoder import load_autoencoder  # needs PyTorch

        return load_autoencoder(stem, config.model, config.training)
    if stem.with_suffix(".joblib").exists():
        return load_model(stem)
    raise ModelError(f"no model file {stem.with_suffix('.pt')} or {stem.with_suffix('.joblib')}")
