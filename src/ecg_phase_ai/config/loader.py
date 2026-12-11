"""Loading and validating YAML configuration (SRS 3.3, 27)."""

from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import yaml

from .schema import (
    AnomalyConfig,
    AppConfig,
    ArtifactConfig,
    BaselineConfig,
    ConfigError,
    CyclesConfig,
    DatasetConfig,
    EvaluationConfig,
    GeneratorConfig,
    ModelConfig,
    PhaseConfig,
    PreprocessingConfig,
    RPeakConfig,
    SignalConfig,
    StorageConfig,
    StreamingConfig,
    SystemConfig,
    ThresholdConfig,
    TrainingConfig,
    UIConfig,
)

# section name -> (yaml file name, dataclass)
SECTIONS: dict[str, tuple[str, type]] = {
    "system": ("system.yaml", SystemConfig),
    "signal": ("signal.yaml", SignalConfig),
    "streaming": ("streaming.yaml", StreamingConfig),
    "storage": ("storage.yaml", StorageConfig),
    "ui": ("ui.yaml", UIConfig),
    "generator": ("generator.yaml", GeneratorConfig),
    "anomalies": ("anomalies.yaml", AnomalyConfig),
    "artifacts": ("artifacts.yaml", ArtifactConfig),
    "dataset": ("dataset.yaml", DatasetConfig),
    "preprocessing": ("preprocessing.yaml", PreprocessingConfig),
    "rpeak": ("rpeak.yaml", RPeakConfig),
    "phase": ("phase.yaml", PhaseConfig),
    "cycles": ("cycles.yaml", CyclesConfig),
    "baselines": ("baselines.yaml", BaselineConfig),
    "model": ("model.yaml", ModelConfig),
    "training": ("training.yaml", TrainingConfig),
    "thresholds": ("thresholds.yaml", ThresholdConfig),
    "evaluation": ("evaluation.yaml", EvaluationConfig),
}


def default_config_dir() -> Path:
    """`configs/` next to `src/` (valid for the editable install used in development)."""
    return Path(__file__).resolve().parents[3] / "configs"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: invalid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name}: top level must be a mapping of 'key: value'")
    return data


def _build(cls: type, data: dict[str, Any], source: str) -> Any:
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"{source}: unknown keys {unknown}; allowed keys: {sorted(known)}")
    try:
        return cls(**data)
    except ConfigError as exc:
        raise ConfigError(f"{source}: {exc}") from exc


def load_config(
    config_dir: str | Path | None = None,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> AppConfig:
    """Load defaults, then files from `config_dir`, then `overrides` (user settings).

    Missing files fall back to defaults. Unknown keys, wrong types and out-of-range values
    raise `ConfigError` with the file name, so a typo is never silently ignored.
    """
    directory = Path(config_dir) if config_dir is not None else default_config_dir()
    overrides = overrides or {}

    unknown_sections = sorted(set(overrides) - set(SECTIONS))
    if unknown_sections:
        raise ConfigError(f"overrides: unknown sections {unknown_sections}; allowed: {sorted(SECTIONS)}")

    built: dict[str, Any] = {}
    for section, (filename, cls) in SECTIONS.items():
        data = _read_yaml(directory / filename)
        data = {**data, **overrides.get(section, {})}
        built[section] = _build(cls, data, filename)
    return AppConfig(**built)


def config_to_dict(config: AppConfig) -> dict[str, dict[str, Any]]:
    """Plain dict of the effective configuration (e.g. for a session config snapshot)."""
    return asdict(config)
