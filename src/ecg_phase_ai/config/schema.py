"""Typed configuration sections with validation (TD-12: dataclasses, no pydantic).

Only parameters that are needed by already-implemented modules live here.
Scientific parameters (filters, thresholds, model hyper-parameters, ...) are added in the
phase that implements and justifies them; they are never guessed in advance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class ConfigError(ValueError):
    """A configuration value is missing, has a wrong type or is out of range."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_int(name: str, value: object, minimum: int | None = None) -> None:
    if not _is_int(value):
        raise ConfigError(f"'{name}' must be an integer, got {value!r}")
    if minimum is not None and value < minimum:  # type: ignore[operator]
        raise ConfigError(f"'{name}' must be >= {minimum}, got {value}")


def _check_positive_number(name: str, value: object) -> None:
    if not _is_number(value) or not math.isfinite(value):  # type: ignore[arg-type]
        raise ConfigError(f"'{name}' must be a finite number, got {value!r}")
    if value <= 0:  # type: ignore[operator]
        raise ConfigError(f"'{name}' must be > 0, got {value}")


def _check_range(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_above: float | None = None,
) -> None:
    if not _is_number(value) or not math.isfinite(value):  # type: ignore[arg-type]
        raise ConfigError(f"'{name}' must be a finite number, got {value!r}")
    if minimum is not None and value < minimum:  # type: ignore[operator]
        raise ConfigError(f"'{name}' must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:  # type: ignore[operator]
        raise ConfigError(f"'{name}' must be <= {maximum}, got {value}")
    if strictly_above is not None and value <= strictly_above:  # type: ignore[operator]
        raise ConfigError(f"'{name}' must be > {strictly_above}, got {value}")


def _check_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise ConfigError(f"'{name}' must be true or false, got {value!r}")


def _check_choice(name: str, value: object, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ConfigError(f"'{name}' must be one of {list(choices)}, got {value!r}")


def _check_nonempty_str(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{name}' must be a non-empty string, got {value!r}")


@dataclass(frozen=True)
class SystemConfig:
    """configs/system.yaml: device, threads, seed, logging."""

    device: str = "auto"  # auto | cpu | cuda (GPU is optional, SRS 2.2)
    torch_threads: int | None = None  # None = PyTorch default; measured in Exp. 7
    seed: int = 42  # default seed for reproducibility (R-27)
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        _check_choice("device", self.device, ("auto", "cpu", "cuda"))
        if self.torch_threads is not None:
            _check_int("torch_threads", self.torch_threads, minimum=1)
        _check_int("seed", self.seed, minimum=0)
        _check_choice("log_level", self.log_level, ("DEBUG", "INFO", "WARNING", "ERROR"))


@dataclass(frozen=True)
class SignalConfig:
    """configs/signal.yaml: sampling rate, context length, calibration length."""

    sampling_rate_hz: float = 360.0  # SRS 4.3 default, configurable
    context_cycles: int = 5  # development start value; Exp. 4 compares 1 / 5 / 10
    calibration_cycles_min: int = 5  # SRS 8.3: 5-10 cycles
    calibration_cycles_max: int = 10

    def __post_init__(self) -> None:
        _check_positive_number("sampling_rate_hz", self.sampling_rate_hz)
        _check_int("context_cycles", self.context_cycles, minimum=1)
        _check_int("calibration_cycles_min", self.calibration_cycles_min, minimum=1)
        _check_int("calibration_cycles_max", self.calibration_cycles_max, minimum=1)
        if self.calibration_cycles_min > self.calibration_cycles_max:
            raise ConfigError(
                "'calibration_cycles_min' must not exceed 'calibration_cycles_max' "
                f"({self.calibration_cycles_min} > {self.calibration_cycles_max})"
            )


@dataclass(frozen=True)
class StreamingConfig:
    """configs/streaming.yaml: chunking, ring buffer, playback speed."""

    chunk_ms: float = 50.0  # architecture range 20-100 ms
    ring_buffer_s: float = 30.0  # architecture range 30-60 s
    playback_speed: float = 1.0

    def __post_init__(self) -> None:
        _check_positive_number("chunk_ms", self.chunk_ms)
        _check_positive_number("ring_buffer_s", self.ring_buffer_s)
        _check_positive_number("playback_speed", self.playback_speed)
        if self.ring_buffer_s * 1000.0 <= self.chunk_ms:
            raise ConfigError("'ring_buffer_s' must be longer than 'chunk_ms'")


@dataclass(frozen=True)
class StorageConfig:
    """configs/storage.yaml: SQLite location and mode (TD-02)."""

    database_path: str = "data/ecg_phase_ai.db"
    wal_mode: bool = True
    busy_timeout_ms: int = 5000

    def __post_init__(self) -> None:
        _check_nonempty_str("database_path", self.database_path)
        _check_bool("wal_mode", self.wal_mode)
        _check_int("busy_timeout_ms", self.busy_timeout_ms, minimum=0)


@dataclass(frozen=True)
class UIConfig:
    """configs/ui.yaml: refresh rate and plot decimation."""

    refresh_interval_ms: int = 500
    max_plot_points: int = 2000

    def __post_init__(self) -> None:
        _check_int("refresh_interval_ms", self.refresh_interval_ms, minimum=100)
        _check_int("max_plot_points", self.max_plot_points, minimum=100)


@dataclass(frozen=True)
class GeneratorConfig:
    """configs/generator.yaml: ECGSYN-style generator, normal rhythm (SRS 4.3).

    Scales are relative to the model defaults (1.0 = McSharry et al., 2003, Table 1).
    Anomaly and artifact parameters are added in the steps that implement them.
    """

    heart_rate_bpm: float = 60.0
    p_amplitude_scale: float = 1.0
    qrs_amplitude_scale: float = 1.0
    t_amplitude_scale: float = 1.0
    width_scale: float = 1.0
    r_amplitude: float = 1.0  # output units: R-peak height of the nominal beat (about 1 mV)
    internal_factor: int = 4  # internal integration rate = factor * sampling rate
    warmup_s: float = 10.0  # discarded start-up time (the model relaxes with a ~1 s time constant)
    # RR variability (McSharry et al., 2003): bimodal spectrum = Mayer waves (LF) + respiration (HF)
    hr_std_bpm: float = 1.0  # 0 = perfectly regular rhythm
    hrv_lf_hz: float = 0.1
    hrv_hf_hz: float = 0.25
    hrv_lf_sigma_hz: float = 0.1
    hrv_hf_sigma_hz: float = 0.1
    hrv_lf_hf_ratio: float = 0.5  # power ratio sigma1^2 / sigma2^2 of the two Gaussians

    def __post_init__(self) -> None:
        _check_range("heart_rate_bpm", self.heart_rate_bpm, minimum=20.0, maximum=250.0)
        _check_range("p_amplitude_scale", self.p_amplitude_scale, minimum=0.0)
        _check_range("qrs_amplitude_scale", self.qrs_amplitude_scale, strictly_above=0.0)
        _check_range("t_amplitude_scale", self.t_amplitude_scale, minimum=0.0)
        _check_range("width_scale", self.width_scale, strictly_above=0.0)
        _check_range("r_amplitude", self.r_amplitude, strictly_above=0.0)
        _check_int("internal_factor", self.internal_factor, minimum=1)
        _check_range("warmup_s", self.warmup_s, minimum=0.0)
        _check_range("hr_std_bpm", self.hr_std_bpm, minimum=0.0, maximum=30.0)
        for name in ("hrv_lf_hz", "hrv_hf_hz", "hrv_lf_sigma_hz", "hrv_hf_sigma_hz", "hrv_lf_hf_ratio"):
            _check_range(name, getattr(self, name), strictly_above=0.0)


@dataclass(frozen=True)
class AppConfig:
    """All configuration sections together."""

    system: SystemConfig
    signal: SignalConfig
    streaming: StreamingConfig
    storage: StorageConfig
    ui: UIConfig
    generator: GeneratorConfig
