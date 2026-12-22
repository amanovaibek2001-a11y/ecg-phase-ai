"""Typed configuration sections with validation (TD-12: dataclasses, no pydantic).

Only parameters that are needed by already-implemented modules live here.
Scientific parameters (filters, thresholds, model hyper-parameters, ...) are added in the
phase that implements and justifies them; they are never guessed in advance.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field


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


LEVELS = ("mild", "moderate", "severe")

# Starting values of the anomaly levels. STYLIZED, NOT CLINICAL (docs/METHODOLOGY.md, section 2.1).
_ANOMALY_DEFAULTS: dict[str, dict] = {
    "rr_change": {
        "episode_beats": [8, 20],
        "faster": {"mild": 0.90, "moderate": 0.75, "severe": 0.60},  # RR multiplier
        "slower": {"mild": 1.10, "moderate": 1.25, "severe": 1.40},
    },
    "premature_beat": {
        "coupling": {"mild": 0.85, "moderate": 0.75, "severe": 0.65},  # RR before the beat / normal RR
        "qrs_width": {"mild": 1.2, "moderate": 1.5, "severe": 2.0},
        "p_scale": {"mild": 1.0, "moderate": 0.0, "severe": 0.0},
        "t_scale": {"mild": 1.0, "moderate": -0.5, "severe": -1.0},
    },
    "qrs_amplitude": {
        "episode_beats": [5, 15],
        "down": {"mild": 0.8, "moderate": 0.6, "severe": 0.4},
        "up": {"mild": 1.25, "moderate": 1.6, "severe": 2.5},
    },
    "qrs_morphology": {
        "episode_beats": [5, 15],
        "width": {"mild": 1.2, "moderate": 1.5, "severe": 2.0},
    },
    "st_change": {
        "episode_beats": [5, 15],
        "shift": {"mild": 0.05, "moderate": 0.10, "severe": 0.20},  # output units (R of a normal beat = 1)
    },
    "missing_component": {
        "episode_beats": [3, 10],
        "scale": {"mild": 0.5, "moderate": 0.0, "severe": -1.0},  # amplitude factor of the P or T wave
    },
}

# block -> (has episode_beats, {level map: (low, high, order)}); order is along mild -> moderate -> severe
_ANOMALY_SPEC: dict[str, tuple[bool, dict[str, tuple[float, float, str]]]] = {
    "rr_change": (True, {"faster": (0.3, 1.0, "decreasing"), "slower": (1.0, 3.0, "increasing")}),
    "premature_beat": (
        False,
        {
            "coupling": (0.3, 1.0, "decreasing"),
            "qrs_width": (1.0, 4.0, "increasing"),
            "p_scale": (-2.0, 2.0, "nonincreasing"),
            "t_scale": (-2.0, 2.0, "nonincreasing"),
        },
    ),
    "qrs_amplitude": (True, {"down": (0.05, 1.0, "decreasing"), "up": (1.0, 5.0, "increasing")}),
    "qrs_morphology": (True, {"width": (1.0, 4.0, "increasing")}),
    "st_change": (True, {"shift": (0.0, 1.0, "increasing")}),
    "missing_component": (True, {"scale": (-2.0, 1.0, "decreasing")}),
}


def _check_anomaly_block(name: str, block: object) -> None:
    has_episode, level_maps = _ANOMALY_SPEC[name]
    if not isinstance(block, dict):
        raise ConfigError(f"'{name}' must be a mapping, got {block!r}")
    allowed = set(level_maps) | ({"episode_beats"} if has_episode else set())
    if set(block) != allowed:
        raise ConfigError(f"'{name}' must contain exactly the keys {sorted(allowed)}, got {sorted(block)}")
    if has_episode:
        episode = block["episode_beats"]
        if (
            not isinstance(episode, (list, tuple))
            or len(episode) != 2
            or not all(_is_int(v) for v in episode)
            or not 1 <= episode[0] <= episode[1] <= 60
        ):
            raise ConfigError(f"'{name}.episode_beats' must be [min, max] with 1 <= min <= max <= 60, got {episode!r}")
    for key, (low, high, order) in level_maps.items():
        levels = block[key]
        if not isinstance(levels, dict) or set(levels) != set(LEVELS):
            raise ConfigError(f"'{name}.{key}' must have exactly the levels {list(LEVELS)}")
        values = [levels[level] for level in LEVELS]
        for level, value in zip(LEVELS, values):
            _check_range(f"{name}.{key}.{level}", value, minimum=low, maximum=high)
        pairs = list(zip(values, values[1:]))
        ok = {
            "decreasing": all(a > b for a, b in pairs),
            "increasing": all(a < b for a, b in pairs),
            "nonincreasing": all(a >= b for a, b in pairs),
        }[order]
        if not ok:
            raise ConfigError(
                f"'{name}.{key}' must be {order} from mild to severe (a stronger level must not be weaker), "
                f"got {values}"
            )


def _anomaly_default(name: str):
    return lambda: copy.deepcopy(_ANOMALY_DEFAULTS[name])


@dataclass(frozen=True)
class AnomalyConfig:
    """configs/anomalies.yaml: placement and levels of the injected pathological anomalies (SRS 4.2).

    Each anomaly block (rr_change, ...) is replaced as a whole when it appears in the YAML file.
    """

    min_normal_start_s: float = 15.0  # normal rhythm at the start of a record (calibration, filter settling)
    tail_s: float = 3.0  # normal rhythm required after the last event
    gap_beats: list = field(default_factory=lambda: [10, 25])  # normal beats between events: [min, max]
    rr_change: dict = field(default_factory=_anomaly_default("rr_change"))
    premature_beat: dict = field(default_factory=_anomaly_default("premature_beat"))
    qrs_amplitude: dict = field(default_factory=_anomaly_default("qrs_amplitude"))
    qrs_morphology: dict = field(default_factory=_anomaly_default("qrs_morphology"))
    st_change: dict = field(default_factory=_anomaly_default("st_change"))
    missing_component: dict = field(default_factory=_anomaly_default("missing_component"))

    def __post_init__(self) -> None:
        _check_range("min_normal_start_s", self.min_normal_start_s, minimum=0.0)
        _check_range("tail_s", self.tail_s, minimum=0.0)
        gap = self.gap_beats
        if (
            not isinstance(gap, (list, tuple))
            or len(gap) != 2
            or not all(_is_int(v) for v in gap)
            or not 1 <= gap[0] <= gap[1] <= 200
        ):
            raise ConfigError(f"'gap_beats' must be [min, max] with 1 <= min <= max <= 200, got {gap!r}")
        for name in _ANOMALY_SPEC:
            _check_anomaly_block(name, getattr(self, name))


# Starting values of the artifact levels. STYLIZED. Amplitudes are in output units (R of a normal beat = 1).
_ARTIFACT_DEFAULTS: dict[str, dict] = {
    "baseline_wander": {
        "episode_s": [8.0, 20.0],
        "frequency_hz": [0.1, 0.4],
        "amplitude": {"mild": 0.15, "moderate": 0.4, "severe": 1.0},
    },
    "powerline": {
        "episode_s": [8.0, 20.0],
        "amplitude": {"mild": 0.05, "moderate": 0.15, "severe": 0.4},
    },
    "muscle_noise": {
        "episode_s": [5.0, 15.0],
        "band_hz": [20.0, 150.0],
        "rms": {"mild": 0.03, "moderate": 0.08, "severe": 0.2},
    },
    "dropout": {
        "duration_s": {"mild": 0.5, "moderate": 1.5, "severe": 4.0},
    },
    "saturation": {
        "episode_s": [5.0, 15.0],
        "limit": {"mild": 0.9, "moderate": 0.6, "severe": 0.3},
    },
}

# block -> (episode_s present, {range key: (low, high)}, {level map: (low, high, order)})
_ARTIFACT_SPEC: dict[str, tuple[bool, dict[str, tuple[float, float]], dict[str, tuple[float, float, str]]]] = {
    "baseline_wander": (True, {"frequency_hz": (0.02, 2.0)}, {"amplitude": (0.0, 5.0, "increasing")}),
    "powerline": (True, {}, {"amplitude": (0.0, 5.0, "increasing")}),
    "muscle_noise": (True, {"band_hz": (1.0, 1000.0)}, {"rms": (0.0, 5.0, "increasing")}),
    "dropout": (False, {}, {"duration_s": (0.1, 30.0, "increasing")}),
    "saturation": (True, {}, {"limit": (0.05, 5.0, "decreasing")}),
}


def _check_pair(name: str, value: object, low: float, high: float, *, strict: bool) -> None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"'{name}' must be [min, max], got {value!r}")
    for i, v in enumerate(value):
        _check_range(f"{name}[{i}]", v, minimum=low, maximum=high)
    if (value[0] >= value[1]) if strict else (value[0] > value[1]):
        raise ConfigError(f"'{name}' must satisfy min {'<' if strict else '<='} max, got {list(value)}")


def _check_levels(name: str, levels: object, low: float, high: float, order: str) -> None:
    if not isinstance(levels, dict) or set(levels) != set(LEVELS):
        raise ConfigError(f"'{name}' must have exactly the levels {list(LEVELS)}")
    values = [levels[level] for level in LEVELS]
    for level, value in zip(LEVELS, values):
        _check_range(f"{name}.{level}", value, minimum=low, maximum=high)
    pairs = list(zip(values, values[1:]))
    ok = all(a < b for a, b in pairs) if order == "increasing" else all(a > b for a, b in pairs)
    if not ok:
        raise ConfigError(f"'{name}' must be {order} from mild to severe, got {values}")


def _check_artifact_block(name: str, block: object) -> None:
    has_episode, ranges, level_maps = _ARTIFACT_SPEC[name]
    if not isinstance(block, dict):
        raise ConfigError(f"'{name}' must be a mapping, got {block!r}")
    allowed = set(ranges) | set(level_maps) | ({"episode_s"} if has_episode else set())
    if set(block) != allowed:
        raise ConfigError(f"'{name}' must contain exactly the keys {sorted(allowed)}, got {sorted(block)}")
    if has_episode:
        _check_pair(f"{name}.episode_s", block["episode_s"], 0.5, 120.0, strict=False)
    for key, (low, high) in ranges.items():
        _check_pair(f"{name}.{key}", block[key], low, high, strict=True)
    for key, (low, high, order) in level_maps.items():
        _check_levels(f"{name}.{key}", block[key], low, high, order)


def _artifact_default(name: str):
    return lambda: copy.deepcopy(_ARTIFACT_DEFAULTS[name])


@dataclass(frozen=True)
class ArtifactConfig:
    """configs/artifacts.yaml: technical artifacts and noise (SRS 4.2, 6.4).

    Artifacts are labelled `kind = artifact`: they are NOT anomalies of the heart. Placement uses
    `anomalies.min_normal_start_s` and `anomalies.tail_s`. Each block is replaced as a whole when edited.
    """

    powerline_hz: float = 50.0  # mains frequency; 60 for recordings made in 60 Hz countries (e.g. MIT-BIH)
    margin_s: float = 2.0  # free time between any two labelled events
    background_noise_rms: float = 0.0  # continuous white noise over the whole record (0 = off), not an event
    baseline_wander: dict = field(default_factory=_artifact_default("baseline_wander"))
    powerline: dict = field(default_factory=_artifact_default("powerline"))
    muscle_noise: dict = field(default_factory=_artifact_default("muscle_noise"))
    dropout: dict = field(default_factory=_artifact_default("dropout"))
    saturation: dict = field(default_factory=_artifact_default("saturation"))

    def __post_init__(self) -> None:
        _check_range("powerline_hz", self.powerline_hz, strictly_above=0.0)
        _check_range("margin_s", self.margin_s, minimum=0.0)
        _check_range("background_noise_rms", self.background_noise_rms, minimum=0.0, maximum=5.0)
        for name in _ARTIFACT_SPEC:
            _check_artifact_block(name, getattr(self, name))


DATASET_KINDS = ("normal", "mild", "moderate", "severe", "noise_artifacts")  # SRS 4.5

_DATASET_DEFAULTS: dict[str, dict] = {
    "records": {"normal": 30, "mild": 10, "moderate": 10, "severe": 10, "noise_artifacts": 10},
    "split": {"train": 0.6, "val": 0.2, "test": 0.2},
    # every record is a "virtual patient": its parameters are drawn uniformly from these ranges
    "profile": {
        "heart_rate_bpm": [55.0, 95.0],
        "hr_std_bpm": [0.5, 3.0],
        "p_amplitude_scale": [0.8, 1.2],
        "qrs_amplitude_scale": [0.85, 1.15],
        "t_amplitude_scale": [0.8, 1.2],
        "width_scale": [0.9, 1.1],
        "background_noise_rms": [0.0, 0.02],
    },
}

# profile parameter -> (low, high) bounds, same as the matching generator settings
_PROFILE_BOUNDS = {
    "heart_rate_bpm": (20.0, 250.0),
    "hr_std_bpm": (0.0, 30.0),
    "p_amplitude_scale": (0.0, 5.0),
    "qrs_amplitude_scale": (0.05, 5.0),
    "t_amplitude_scale": (0.0, 5.0),
    "width_scale": (0.05, 5.0),
    "background_noise_rms": (0.0, 5.0),
}


def _dataset_default(name: str):
    return lambda: copy.deepcopy(_DATASET_DEFAULTS[name])


@dataclass(frozen=True)
class DatasetConfig:
    """configs/dataset.yaml: synthetic dataset generation (SRS 4.5, 5.4).

    Five kinds of records: normal, mild, moderate, severe (pathological anomalies of that level) and
    noise_artifacts (normal rhythm with technical artifacts of mixed levels). The split into
    train / val / test is made BY RECORD (SRS 5.4). The blocks `records`, `split`, `profile` are
    replaced as a whole when edited.
    """

    master_seed: int = 42
    duration_s: float = 180.0
    events_per_record: list = field(default_factory=lambda: [2, 4])  # pathological events [min, max]
    artifacts_per_record: list = field(default_factory=lambda: [2, 5])  # artifact episodes [min, max]
    csv_export: bool = False  # also write a CSV file of every record (NPZ and JSON are always written)
    records: dict = field(default_factory=_dataset_default("records"))
    split: dict = field(default_factory=_dataset_default("split"))
    profile: dict = field(default_factory=_dataset_default("profile"))

    def __post_init__(self) -> None:
        _check_int("master_seed", self.master_seed, minimum=0)
        _check_range("duration_s", self.duration_s, minimum=30.0, maximum=7200.0)
        for name in ("events_per_record", "artifacts_per_record"):
            value = getattr(self, name)
            if (
                not isinstance(value, (list, tuple))
                or len(value) != 2
                or not all(_is_int(v) for v in value)
                or not 0 <= value[0] <= value[1] <= 20
            ):
                raise ConfigError(f"'{name}' must be [min, max] with 0 <= min <= max <= 20, got {value!r}")
        _check_bool("csv_export", self.csv_export)

        if not isinstance(self.records, dict) or set(self.records) != set(DATASET_KINDS):
            raise ConfigError(f"'records' must have exactly the keys {list(DATASET_KINDS)}, got {self.records!r}")
        for kind, count in self.records.items():
            _check_int(f"records.{kind}", count, minimum=0)

        if not isinstance(self.split, dict) or set(self.split) != {"train", "val", "test"}:
            raise ConfigError(f"'split' must have exactly the keys ['train', 'val', 'test'], got {self.split!r}")
        for name, fraction in self.split.items():
            _check_range(f"split.{name}", fraction, minimum=0.0, maximum=1.0)
        if abs(sum(self.split.values()) - 1.0) > 1e-9:
            raise ConfigError(f"'split' fractions must sum to 1, got {sum(self.split.values())}")

        if not isinstance(self.profile, dict) or set(self.profile) != set(_PROFILE_BOUNDS):
            raise ConfigError(f"'profile' must have exactly the keys {sorted(_PROFILE_BOUNDS)}, got {self.profile!r}")
        for name, (low, high) in _PROFILE_BOUNDS.items():
            _check_pair(f"profile.{name}", self.profile[name], low, high, strict=False)


@dataclass(frozen=True)
class PreprocessingConfig:
    """configs/preprocessing.yaml: causal filters, normalization, signal quality (SRS 6, TD-24).

    All filters are causal (TD-05). Starting values are practical reference points from
    docs/METHODOLOGY.md section 4; they are not claimed to be optimal.
    """

    # --- filters (applied in this order: high-pass, notch, low-pass) ---
    highpass_hz: float = 0.5  # removes baseline wander
    highpass_order: int = 2
    notch_enabled: bool = True
    notch_hz: float = 50.0  # mains frequency; 60 for recordings from 60 Hz countries (MIT-BIH)
    notch_q: float = 30.0  # quality factor: larger = narrower notch
    lowpass_hz: float = 40.0  # removes high-frequency noise
    lowpass_order: int = 4
    # --- amplitude normalization ---
    normalization: str = "frozen"  # frozen: scale fixed from a reference segment | rolling: scale follows the signal
    rolling_window_s: float = 10.0
    rolling_hop_s: float = 1.0  # statistics are refreshed every hop (independent of the chunk size)
    # --- signal quality (SRS 6.4), evaluated per block; thresholds are relative to the reference amplitude ---
    quality_block_s: float = 1.0
    quality_sub_window_s: float = 0.5  # flat-line check uses windows this long
    quality_flat_std_rel: float = 0.16  # a sub-window is flat if its std < this * reference amplitude
    quality_flat_fraction_min: float = 1.0  # block is "flat" if at least this share of sub-windows is flat (1.0: all, a lost signal)
    quality_clip_run_s: float = 0.015  # block is "clipped" if this many seconds of consecutive samples equal its max or min
    quality_hf_qrs_max: float = 0.05  # block is "noisy" if rms above lowpass_hz / median R height of the reference exceeds this
    quality_gap_fraction_max: float = 0.0  # block has "gaps" if the share of NaN/Inf samples exceeds this

    def __post_init__(self) -> None:
        _check_range("highpass_hz", self.highpass_hz, strictly_above=0.0, maximum=5.0)
        _check_int("highpass_order", self.highpass_order, minimum=1)
        _check_int("lowpass_order", self.lowpass_order, minimum=1)
        _check_bool("notch_enabled", self.notch_enabled)
        _check_range("notch_hz", self.notch_hz, strictly_above=0.0)
        _check_range("notch_q", self.notch_q, strictly_above=0.0, maximum=500.0)
        _check_range("lowpass_hz", self.lowpass_hz, strictly_above=0.0)
        if self.lowpass_hz <= self.highpass_hz:
            raise ConfigError("'lowpass_hz' must be above 'highpass_hz'")
        _check_choice("normalization", self.normalization, ("frozen", "rolling"))
        _check_range("rolling_window_s", self.rolling_window_s, strictly_above=0.0)
        _check_range("rolling_hop_s", self.rolling_hop_s, strictly_above=0.0)
        if self.rolling_hop_s > self.rolling_window_s:
            raise ConfigError("'rolling_hop_s' must not exceed 'rolling_window_s'")
        _check_range("quality_block_s", self.quality_block_s, minimum=0.1, maximum=60.0)
        _check_range("quality_sub_window_s", self.quality_sub_window_s, minimum=0.02, maximum=10.0)
        if self.quality_sub_window_s > self.quality_block_s:
            raise ConfigError("'quality_sub_window_s' must not exceed 'quality_block_s'")
        _check_range("quality_flat_std_rel", self.quality_flat_std_rel, minimum=0.0, maximum=10.0)
        _check_range("quality_flat_fraction_min", self.quality_flat_fraction_min, strictly_above=0.0, maximum=1.0)
        _check_range("quality_clip_run_s", self.quality_clip_run_s, strictly_above=0.0, maximum=1.0)
        _check_range("quality_hf_qrs_max", self.quality_hf_qrs_max, strictly_above=0.0, maximum=1000.0)
        _check_range("quality_gap_fraction_max", self.quality_gap_fraction_max, minimum=0.0, maximum=1.0)


@dataclass(frozen=True)
class RPeakConfig:
    """configs/rpeak.yaml: streaming R-peak detector in the spirit of Pan-Tompkins (SRS 8.2, TD-15, TD-27).

    Starting values from the original method; localization, refine window and threshold tuned on MIT-BIH TRAIN records only (step 3.5).
    """

    band_low_hz: float = 5.0  # band-pass that keeps the energy of the QRS complex
    band_high_hz: float = 15.0
    band_order: int = 2  # Butterworth order of each edge
    integration_window_s: float = 0.15  # moving-window integration of the squared derivative
    refractory_s: float = 0.2  # no second beat this soon after a beat
    t_wave_window_s: float = 0.36  # a candidate this soon after a beat is checked against the T wave
    t_slope_ratio: float = 0.5  # ... it is a T wave if its slope is below this share of the previous QRS slope
    learning_s: float = 2.0  # thresholds are initialised from this many seconds at the start
    threshold_factor: float = 0.30  # threshold = noise + factor * (signal - noise)
    searchback_factor: float = 1.66  # look back for a missed beat after this many average RR intervals
    localization_window_s: float = 0.3  # R is searched this far before the decision peak of the energy curve
    localization: str = "energy"  # "energy": steepest-slope centre; "polarity": extreme of the input of the majority polarity
    refine_window_s: float = 0.10  # "energy": the extreme of the input is taken this far around the energy centre
    energy_smooth_s: float = 0.04  # "energy": the squared derivative is averaged over this time to find the centre
    confirm_window_s: float = 0.0  # a beat is confirmed this long after its first candidate; 0 = at once (see rpeak.py)
    rr_history: int = 8  # number of last RR intervals in the average
    buffer_s: float = 10.0  # how much of the past is kept for localisation and search-back
    gap_max_s: float = 3.0  # a stretch without any detected beat longer than this is a dropout of detection (step 3.6, TD-32)

    def __post_init__(self) -> None:
        _check_range("band_low_hz", self.band_low_hz, strictly_above=0.0)
        _check_range("band_high_hz", self.band_high_hz, strictly_above=0.0)
        if self.band_high_hz <= self.band_low_hz:
            raise ConfigError("'band_high_hz' must be above 'band_low_hz'")
        _check_int("band_order", self.band_order, minimum=1)
        _check_range("integration_window_s", self.integration_window_s, minimum=0.02, maximum=1.0)
        _check_range("refractory_s", self.refractory_s, minimum=0.05, maximum=1.0)
        _check_range("t_wave_window_s", self.t_wave_window_s, minimum=0.05, maximum=2.0)
        if self.t_wave_window_s < self.refractory_s:
            raise ConfigError("'t_wave_window_s' must not be shorter than 'refractory_s'")
        _check_range("t_slope_ratio", self.t_slope_ratio, minimum=0.0, maximum=1.0)
        _check_range("learning_s", self.learning_s, minimum=0.5, maximum=30.0)
        _check_range("threshold_factor", self.threshold_factor, strictly_above=0.0, maximum=1.0)
        _check_range("searchback_factor", self.searchback_factor, minimum=1.0, maximum=5.0)
        _check_range("localization_window_s", self.localization_window_s, minimum=0.05, maximum=1.0)
        if self.localization not in ("polarity", "energy"):
            raise ConfigError("'localization' must be 'polarity' or 'energy'")
        _check_range("refine_window_s", self.refine_window_s, strictly_above=0.0, maximum=self.localization_window_s)
        _check_range("energy_smooth_s", self.energy_smooth_s, strictly_above=0.0, maximum=0.5)
        _check_range("confirm_window_s", self.confirm_window_s, minimum=0.0, maximum=self.refractory_s)
        _check_int("rr_history", self.rr_history, minimum=2)
        _check_range("gap_max_s", self.gap_max_s, minimum=1.0, maximum=60.0)
        _check_range("buffer_s", self.buffer_s, minimum=3.0, maximum=120.0)


@dataclass(frozen=True)
class PhaseConfig:
    """configs/phase.yaml: causal Hilbert transformer (SRS 7, Phase 4, step 4.1).

    `hilbert_length` = 201 was chosen in step 4.2 (TD-35) by a criterion fixed on train and confirmed on val.
    """

    hilbert_length: int = 201  # odd number of FIR taps; group delay = (length - 1) / 2 samples
    window: str = "hamming"  # "hamming" | "kaiser"
    kaiser_beta: float = 8.0  # used only with window "kaiser"
    mask_min_amplitude: float = 0.1  # phase and frequency are "not defined" where the amplitude is below this share of the reference R height
    narrow_low_hz: float = 3.0  # step 4.4, variant V2: band-pass in front of the Hilbert transformer; 3-20 Hz chosen by the criterion on train and val (TD-37)
    narrow_high_hz: float = 20.0
    narrow_order: int = 2  # Butterworth order of the band-pass (the band-pass has twice as many poles)
    qrs_half_window_s: float = 0.04  # step 4.5: the QRS window of the cycle features is R +- this (fixed by the QRS width, not tuned)
    min_frequency_samples: int = 5  # step 4.5: a frequency feature needs at least this many samples with a defined frequency

    def __post_init__(self) -> None:
        _check_int("hilbert_length", self.hilbert_length, minimum=11)
        if self.hilbert_length > 1001:
            raise ConfigError(f"'hilbert_length' must be <= 1001, got {self.hilbert_length}")
        if self.hilbert_length % 2 == 0:
            raise ConfigError(f"'hilbert_length' must be odd (type III FIR), got {self.hilbert_length}")
        _check_choice("window", self.window, ("hamming", "kaiser"))
        _check_range("kaiser_beta", self.kaiser_beta, minimum=0.0, maximum=20.0)
        _check_range("mask_min_amplitude", self.mask_min_amplitude, strictly_above=0.0, maximum=1.0)
        _check_range("narrow_low_hz", self.narrow_low_hz, strictly_above=0.0, maximum=1000.0)
        _check_range("narrow_high_hz", self.narrow_high_hz, strictly_above=0.0, maximum=1000.0)
        if not self.narrow_low_hz < self.narrow_high_hz:
            raise ConfigError(f"'narrow_low_hz' must be below 'narrow_high_hz', got {self.narrow_low_hz} and {self.narrow_high_hz}")
        _check_int("narrow_order", self.narrow_order, minimum=1)
        _check_range("qrs_half_window_s", self.qrs_half_window_s, strictly_above=0.0, maximum=0.2)
        _check_int("min_frequency_samples", self.min_frequency_samples, minimum=2)
        if self.narrow_order > 6:
            raise ConfigError(f"'narrow_order' must be <= 6, got {self.narrow_order}")


@dataclass(frozen=True)
class CyclesConfig:
    """configs/cycles.yaml: the window of a cardiac cycle given to the models (Phase 5, step 5.1, TD-39).

    The window is fixed in time (not stretched to the cycle length), so that the RR information is not erased (METHODOLOGY 7).
    Both values are fixed in advance by the typical P-QRS-T duration, they are not tuned on validation data.
    """

    pre_s: float = 0.25  # seconds before the R peak (P wave and the start of the QRS)
    post_s: float = 0.45  # seconds after the R peak (ST segment and the T wave)

    def __post_init__(self) -> None:
        _check_range("pre_s", self.pre_s, strictly_above=0.0, maximum=1.0)
        _check_range("post_s", self.post_s, strictly_above=0.0, maximum=2.0)


@dataclass(frozen=True)
class BaselineConfig:
    """configs/baselines.yaml: classical baselines without a neural network (Phase 5, step 5.2, TD-40).

    All values are fixed in advance (usual defaults), they are not tuned on validation data.
    """

    pca_variance: float = 0.95  # PCA keeps components that explain this share of the variance of the normal training cycles
    forest_trees: int = 200  # Isolation Forest
    forest_samples: int = 256  # rows drawn for every tree
    rule_reference_s: float = 15.0  # the reference RR of the rule baseline is the median RR of the cycles in the first seconds of the record
    rule_amplitude_window_s: float = 0.015  # the R amplitude of the rule baseline is the largest |value| of the window within R +- this

    def __post_init__(self) -> None:
        _check_range("pca_variance", self.pca_variance, strictly_above=0.0, maximum=1.0)
        _check_int("forest_trees", self.forest_trees, minimum=10)
        _check_int("forest_samples", self.forest_samples, minimum=2)
        _check_range("rule_reference_s", self.rule_reference_s, strictly_above=1.0, maximum=120.0)
        _check_range("rule_amplitude_window_s", self.rule_amplitude_window_s, strictly_above=0.0, maximum=0.1)


@dataclass(frozen=True)
class ModelConfig:
    """configs/model.yaml: architecture of the neural networks (Phase 5; step 5.3: Dense autoencoder, TD-41; step 5.4: Conv autoencoder, TD-42).

    Sizes are fixed in advance and are not tuned on validation data. Dense: for an input of `d` numbers every hidden layer is at most `d` wide
    and the latent size is at most `d // 4` (at least 2), so that a narrow input (variant B, 16 numbers) still has a bottleneck.
    Conv: three strided 1D convolutions over the ECG window; RR (and for the input C the phase features and their masks) pass through a small
    side branch and join the window in the latent layer; the input B has no window and is not served by the Conv autoencoder.
    """

    dense_hidden: list = field(default_factory=lambda: [128, 64])  # widths of the encoder layers before the latent layer (the decoder mirrors them)
    dense_latent: int = 16  # size of the latent layer
    conv_channels: list = field(default_factory=lambda: [16, 32, 64])  # channels of the convolutions (every one halves the length)
    conv_kernels: list = field(default_factory=lambda: [7, 7, 5])  # odd kernel sizes, one per convolution
    conv_latent: int = 16
    conv_side_hidden: int = 16  # width of the side branch (RR, phase features, masks)
    lstm_embed: int = 64  # LSTM autoencoder (step 6.9, TD-55): width of the embedding of one cycle before the LSTM
    lstm_hidden: int = 64  # hidden size of the LSTM layers (both autoencoders with a sequence of cycles)
    lstm_latent: int = 16  # size of the latent layer that summarizes the whole sequence of K cycles

    def __post_init__(self) -> None:
        if not isinstance(self.dense_hidden, (list, tuple)) or not 1 <= len(self.dense_hidden) <= 6:
            raise ConfigError(f"'dense_hidden' must be a list of 1-6 layer widths, got {self.dense_hidden!r}")
        for width in self.dense_hidden:
            _check_int("dense_hidden[]", width, minimum=2)
        if list(self.dense_hidden) != sorted(self.dense_hidden, reverse=True):
            raise ConfigError(f"'dense_hidden' must not grow from layer to layer, got {list(self.dense_hidden)}")
        _check_int("dense_latent", self.dense_latent, minimum=2)
        if self.dense_latent > min(self.dense_hidden):
            raise ConfigError("'dense_latent' must not exceed the narrowest hidden layer")
        if not isinstance(self.conv_channels, (list, tuple)) or not 1 <= len(self.conv_channels) <= 4:
            raise ConfigError(f"'conv_channels' must be a list of 1-4 channel counts, got {self.conv_channels!r}")
        for c in self.conv_channels:
            _check_int("conv_channels[]", c, minimum=1)
        if not isinstance(self.conv_kernels, (list, tuple)) or len(self.conv_kernels) != len(self.conv_channels):
            raise ConfigError("'conv_kernels' must have one kernel size per entry of 'conv_channels'")
        for k in self.conv_kernels:
            _check_int("conv_kernels[]", k, minimum=3)
            if k % 2 == 0:
                raise ConfigError(f"'conv_kernels' must be odd numbers, got {list(self.conv_kernels)}")
        _check_int("conv_latent", self.conv_latent, minimum=2)
        _check_int("conv_side_hidden", self.conv_side_hidden, minimum=2)
        _check_int("lstm_embed", self.lstm_embed, minimum=2)
        _check_int("lstm_hidden", self.lstm_hidden, minimum=2)
        _check_int("lstm_latent", self.lstm_latent, minimum=2)


@dataclass(frozen=True)
class TrainingConfig:
    """configs/training.yaml: training of the neural networks (Phase 5, step 5.3, TD-41).

    Early stopping looks at the reconstruction error on the clean normal cycles of the validation records (SRS 9.5); the labels of
    pathology are not used for it. Values are fixed in advance. The device and the seed are taken from `system.yaml`.
    """

    epochs: int = 200  # upper limit; early stopping normally ends the training earlier
    batch_size: int = 256
    learning_rate: float = 1e-3  # Adam
    weight_decay: float = 0.0
    patience: int = 15  # epochs without improvement of the validation error before the training stops
    min_delta: float = 1e-4  # smallest decrease of the validation error that counts as an improvement

    def __post_init__(self) -> None:
        _check_int("epochs", self.epochs, minimum=1)
        _check_int("batch_size", self.batch_size, minimum=2)
        _check_range("learning_rate", self.learning_rate, strictly_above=0.0, maximum=1.0)
        _check_range("weight_decay", self.weight_decay, minimum=0.0, maximum=1.0)
        _check_int("patience", self.patience, minimum=1)
        _check_range("min_delta", self.min_delta, minimum=0.0, maximum=1.0)


@dataclass(frozen=True)
class ThresholdConfig:
    """configs/thresholds.yaml: thresholds on the anomaly score (Phase 5, step 5.5, TD-43; SRS 9.7).

    All values are fixed in advance and are not tuned on test data. The score is the reconstruction error in the standardized space (1.0 is the
    error of predicting the mean of the training cycles); a score at or above the threshold is flagged.
    """

    fixed_value: float = 1.0  # fixed threshold in units of the standardized error
    percentile: float = 99.0  # statistical: percentile of the scores of the normal validation cycles
    std_factor: float = 3.0  # statistical: mean + std_factor * standard deviation of the same scores
    adaptive_cycles: int = 30  # adaptive: the first cycles of a record that calibrate its threshold
    adaptive_min_ratio: float = 0.5  # adaptive: the record ratio is kept within these limits
    adaptive_max_ratio: float = 2.0

    def __post_init__(self) -> None:
        _check_range("fixed_value", self.fixed_value, strictly_above=0.0)
        _check_range("percentile", self.percentile, strictly_above=50.0, maximum=100.0)
        _check_range("std_factor", self.std_factor, strictly_above=0.0, maximum=20.0)
        _check_int("adaptive_cycles", self.adaptive_cycles, minimum=5)
        _check_range("adaptive_min_ratio", self.adaptive_min_ratio, strictly_above=0.0, maximum=1.0)
        _check_range("adaptive_max_ratio", self.adaptive_max_ratio, minimum=1.0, maximum=100.0)


@dataclass(frozen=True)
class EvaluationConfig:
    """configs/evaluation.yaml: event-level evaluation (Phase 6, step 6.2, TD-46; SRS 14.4).

    Values are provisional: tolerances and k, m are examined on train and val only (R-04) and fixed before the one look at test.
    """

    merge_gap_cycles: int = 2  # pathology runs separated by at most this many normal cycles form one event
    continuous_share: float = 0.5  # a record with a larger share of pathology cycles is "continuous pathology": reported apart (R-34)
    tolerance_before_s: float = 1.0  # an alarm counts for an event from (start - before) ...
    tolerance_after_s: float = 2.0  # ... to (end + after); the effect of an event reaches outside its label (R-30)
    confirm_k: int = 2  # an alarm needs k suspicious cycles among the last m
    confirm_m: int = 3
    hysteresis_cycles: int = 3  # after an alarm, a new one only after this many normal cycles in a row
    bootstrap_n: int = 2000  # resamples of records for confidence intervals (TD-45)
    confidence: float = 0.95
    bootstrap_seed: int = 0
    selection_fpr_cap: float = 0.03  # step 6.4: a threshold method is admitted if its median held-out share of normal cycles flagged is at most this
    selection_f1_tie: float = 0.01  # step 6.4: methods whose median F1 is within this of the best count as tied; the order of preference then decides
    seed_agreement: float = 0.8  # Exp. 3: a difference between inputs is called shown if its interval excludes 0 with the same sign in this share of the seeds

    def __post_init__(self) -> None:
        _check_int("merge_gap_cycles", self.merge_gap_cycles, minimum=0)
        _check_range("continuous_share", self.continuous_share, strictly_above=0.0, maximum=1.0)
        _check_range("tolerance_before_s", self.tolerance_before_s, minimum=0.0, maximum=30.0)
        _check_range("tolerance_after_s", self.tolerance_after_s, minimum=0.0, maximum=30.0)
        _check_int("confirm_k", self.confirm_k, minimum=1)
        _check_int("confirm_m", self.confirm_m, minimum=1)
        if self.confirm_k > self.confirm_m:
            raise ConfigError(f"'confirm_k' ({self.confirm_k}) must not exceed 'confirm_m' ({self.confirm_m})")
        _check_int("hysteresis_cycles", self.hysteresis_cycles, minimum=1)
        _check_int("bootstrap_n", self.bootstrap_n, minimum=10)
        _check_range("confidence", self.confidence, minimum=0.5, maximum=0.999)
        _check_int("bootstrap_seed", self.bootstrap_seed, minimum=0)
        _check_range("seed_agreement", self.seed_agreement, strictly_above=0.5, maximum=1.0)
        _check_range("selection_fpr_cap", self.selection_fpr_cap, strictly_above=0.0, maximum=1.0)
        _check_range("selection_f1_tie", self.selection_f1_tie, minimum=0.0, maximum=0.5)


@dataclass(frozen=True)
class AppConfig:
    """All configuration sections together."""

    system: SystemConfig
    signal: SignalConfig
    streaming: StreamingConfig
    storage: StorageConfig
    ui: UIConfig
    generator: GeneratorConfig
    anomalies: AnomalyConfig
    artifacts: ArtifactConfig
    dataset: DatasetConfig
    preprocessing: PreprocessingConfig
    rpeak: RPeakConfig
    phase: PhaseConfig
    cycles: CyclesConfig
    baselines: BaselineConfig
    model: ModelConfig
    training: TrainingConfig
    thresholds: ThresholdConfig
    evaluation: EvaluationConfig
