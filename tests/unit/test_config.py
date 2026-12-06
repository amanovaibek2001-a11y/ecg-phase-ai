"""Phase 1: configuration loading and validation."""

import json

import pytest

from ecg_phase_ai.config import ConfigError, config_to_dict, default_config_dir, load_config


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
