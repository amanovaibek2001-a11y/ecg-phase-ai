"""Configuration loading and validation (see docs/ARCHITECTURE.md, section 12)."""

from .loader import config_to_dict, default_config_dir, load_config
from .schema import (
    DATASET_KINDS,
    LEVELS,
    AnomalyConfig,
    AppConfig,
    ArtifactConfig,
    ConfigError,
    DatasetConfig,
    GeneratorConfig,
    PhaseConfig,
    PreprocessingConfig,
    RPeakConfig,
    SignalConfig,
    StorageConfig,
    StreamingConfig,
    SystemConfig,
    UIConfig,
)

__all__ = [
    "DATASET_KINDS",
    "LEVELS",
    "AnomalyConfig",
    "AppConfig",
    "ArtifactConfig",
    "ConfigError",
    "DatasetConfig",
    "GeneratorConfig",
    "PhaseConfig",
    "PreprocessingConfig",
    "RPeakConfig",
    "SignalConfig",
    "StorageConfig",
    "StreamingConfig",
    "SystemConfig",
    "UIConfig",
    "config_to_dict",
    "default_config_dir",
    "load_config",
]
