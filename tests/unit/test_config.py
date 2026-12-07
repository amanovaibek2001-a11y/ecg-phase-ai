"""Phase 1: configuration loading and validation."""

import json

import pytest

from ecg_phase_ai.config import AnomalyConfig, ConfigError, config_to_dict, default_config_dir, load_config


def write(directory, name, text):
    (directory / name).write_text(text, encoding="utf-8")


def test_defaults_without_files(tmp_path):
    cfg = load_config(tmp_path)
    assert cfg.signal.sampling_rate_hz == 360.0
    assert cfg.system.device == "auto"
    assert cfg.storage.wal_mode is True


def test_shipped_configs_load():
    assert default_config_dir().is_dir()
    cfg = load_config()  # configs/ of the project
    assert cfg.streaming.chunk_ms > 0


def test_yaml_overrides_default(tmp_path):
    write(tmp_path, "streaming.yaml", "chunk_ms: 40.0\n")
    assert load_config(tmp_path).streaming.chunk_ms == 40.0


def test_user_overrides_win_over_files(tmp_path):
    write(tmp_path, "streaming.yaml", "chunk_ms: 40.0\n")
    cfg = load_config(tmp_path, overrides={"streaming": {"chunk_ms": 25.0}})
    assert cfg.streaming.chunk_ms == 25.0


def test_empty_yaml_file_uses_defaults(tmp_path):
    write(tmp_path, "ui.yaml", "")
    assert load_config(tmp_path).ui.refresh_interval_ms == 500


def test_unknown_key_is_rejected(tmp_path):
    write(tmp_path, "streaming.yaml", "chunk_msec: 40\n")
    with pytest.raises(ConfigError, match="streaming.yaml.*unknown keys"):
        load_config(tmp_path)


def test_unknown_override_section_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="unknown sections"):
        load_config(tmp_path, overrides={"nonsense": {"a": 1}})


@pytest.mark.parametrize(
    ("filename", "text"),
    [
        ("streaming.yaml", "chunk_ms: -1\n"),
        ("streaming.yaml", "chunk_ms: abc\n"),
        ("streaming.yaml", "ring_buffer_s: 0.01\nchunk_ms: 50\n"),
        ("system.yaml", "device: tpu\n"),
        ("system.yaml", "seed: true\n"),
        ("system.yaml", "torch_threads: 0\n"),
        ("signal.yaml", "calibration_cycles_min: 11\ncalibration_cycles_max: 10\n"),
        ("storage.yaml", "wal_mode: maybe\n"),
        ("ui.yaml", "refresh_interval_ms: 10\n"),
        ("generator.yaml", "heart_rate_bpm: 500\n"),
        ("generator.yaml", "qrs_amplitude_scale: 0\n"),
        ("generator.yaml", "internal_factor: 0\n"),
        ("generator.yaml", "hr_std_bpm: -1\n"),
        ("generator.yaml", "hrv_lf_hf_ratio: 0\n"),
    ],
)
def test_invalid_values_are_rejected(tmp_path, filename, text):
    write(tmp_path, filename, text)
    with pytest.raises(ConfigError, match=filename):
        load_config(tmp_path)


def test_broken_yaml_is_rejected(tmp_path):
    write(tmp_path, "system.yaml", "device: [unclosed\n")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(tmp_path)


def test_top_level_must_be_mapping(tmp_path):
    write(tmp_path, "system.yaml", "- a\n- b\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(tmp_path)


def test_config_snapshot_is_json_serializable(tmp_path):
    snapshot = config_to_dict(load_config(tmp_path))
    assert json.loads(json.dumps(snapshot))["signal"]["sampling_rate_hz"] == 360.0


def test_shipped_anomaly_levels_equal_code_defaults():
    assert load_config().anomalies == AnomalyConfig()


@pytest.mark.parametrize(
    "text",
    [
        "gap_beats: [30, 10]\n",
        "tail_s: -1\n",
        "qrs_morphology: {episode_beats: [5, 15], width: {mild: 2.0, moderate: 1.5, severe: 1.2}}\n",  # not increasing
        "qrs_morphology: {episode_beats: [5, 15], width: {mild: 1.2, moderate: 1.5}}\n",  # level missing
        "qrs_morphology: {episode_beats: [0, 15], width: {mild: 1.2, moderate: 1.5, severe: 2.0}}\n",
        "qrs_morphology: {width: {mild: 1.2, moderate: 1.5, severe: 2.0}}\n",  # episode_beats missing
        "rr_change: {episode_beats: [8, 20], faster: {mild: 0.9, moderate: 0.75, severe: 0.6}}\n",  # slower missing
        "st_change: {episode_beats: [5, 15], shift: {mild: 0.05, moderate: 0.1, severe: 5.0}}\n",  # out of range
    ],
)
def test_invalid_anomaly_settings_are_rejected(tmp_path, text):
    write(tmp_path, "anomalies.yaml", text)
    with pytest.raises(ConfigError, match="anomalies.yaml"):
        load_config(tmp_path)


def test_anomaly_levels_can_be_changed_in_yaml(tmp_path):
    write(tmp_path, "anomalies.yaml", "qrs_morphology: {episode_beats: [4, 6], width: {mild: 1.1, moderate: 1.3, severe: 1.8}}\n")
    cfg = load_config(tmp_path)
    assert cfg.anomalies.qrs_morphology["width"]["severe"] == 1.8
    assert cfg.anomalies.rr_change["faster"]["mild"] == 0.90  # other blocks keep their defaults


def test_shipped_artifact_settings_equal_code_defaults():
    from ecg_phase_ai.config import ArtifactConfig
    assert load_config().artifacts == ArtifactConfig()


@pytest.mark.parametrize(
    "text",
    [
        "powerline_hz: 0\n",
        "margin_s: -1\n",
        "dropout: {duration_s: {mild: 3.0, moderate: 1.5, severe: 0.5}}\n",  # must increase
        "saturation: {episode_s: [5, 15], limit: {mild: 0.3, moderate: 0.6, severe: 0.9}}\n",  # must decrease
        "muscle_noise: {episode_s: [5, 15], band_hz: [150, 20], rms: {mild: 0.03, moderate: 0.08, severe: 0.2}}\n",
        "powerline: {amplitude: {mild: 0.05, moderate: 0.15, severe: 0.4}}\n",  # episode_s missing
        "baseline_wander: {episode_s: [8, 20], frequency_hz: [0.1, 0.4]}\n",  # amplitude missing
    ],
)
def test_invalid_artifact_settings_are_rejected(tmp_path, text):
    write(tmp_path, "artifacts.yaml", text)
    with pytest.raises(ConfigError, match="artifacts.yaml"):
        load_config(tmp_path)


def test_shipped_dataset_settings_equal_code_defaults():
    from ecg_phase_ai.config import DatasetConfig
    assert load_config().dataset == DatasetConfig()


@pytest.mark.parametrize(
    "text",
    [
        "duration_s: 5\n",
        "events_per_record: [3, 2]\n",
        "artifacts_per_record: [-1, 2]\n",
        "csv_export: maybe\n",
        "split: {train: 0.5, val: 0.2, test: 0.2}\n",
        "split: {train: 0.8, val: 0.2}\n",
        "records: {normal: 5, mild: 1, moderate: 1, severe: 1}\n",
        "records: {normal: -5, mild: 1, moderate: 1, severe: 1, noise_artifacts: 1}\n",
        "profile: {heart_rate_bpm: [95, 55], hr_std_bpm: [0.5, 3], p_amplitude_scale: [0.8, 1.2], qrs_amplitude_scale: [0.85, 1.15], t_amplitude_scale: [0.8, 1.2], width_scale: [0.9, 1.1], background_noise_rms: [0, 0.02]}\n",
    ],
)
def test_invalid_dataset_settings_are_rejected(tmp_path, text):
    write(tmp_path, "dataset.yaml", text)
    with pytest.raises(ConfigError, match="dataset.yaml"):
        load_config(tmp_path)
