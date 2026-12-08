"""Documentation must stay consistent with the code (the data dictionary lists what the files really contain)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ecg_phase_ai.generator.labels import TYPE_CODES

DOCS = Path(__file__).resolve().parents[2] / "docs"
NPZ_KEYS = ["signal", "fs", "kind", "anomaly_type", "severity", "event_id", "r_samples", "beat_bounds_s", "rr_s"]


def _dictionary() -> str:
    return (DOCS / "DATA_DICTIONARY.md").read_text(encoding="utf-8")


def test_data_dictionary_lists_every_npz_key():
    text = _dictionary()
    for key in NPZ_KEYS:
        assert f"`{key}`" in text, key


def test_data_dictionary_lists_every_type_code():
    text = _dictionary()
    for name, code in TYPE_CODES.items():
        assert f"| {code} | `{name}`" in text, name


def test_npz_keys_in_the_dictionary_match_a_written_file(tmp_path):
    from ecg_phase_ai.config import load_config
    from ecg_phase_ai.datasets import build_dataset

    out = tmp_path / "ds"
    build_dataset(
        load_config(),
        out,
        counts={"normal": 1, "mild": 0, "moderate": 0, "severe": 0, "noise_artifacts": 0},
        duration_s=60.0,
        master_seed=1,
        csv=False,
        force=False,
        progress=None,
    )
    with np.load(next((out / "records").glob("*.npz"))) as data:
        assert sorted(data.files) == sorted(NPZ_KEYS)


def test_project_documents_exist():
    for name in [
        "ARCHITECTURE.md",
        "METHODOLOGY.md",
        "TECHNICAL_DECISIONS.md",
        "DEVELOPMENT_ROADMAP.md",
        "RISK_REGISTER.md",
        "DATA_DICTIONARY.md",
        "CHANGELOG.md",
    ]:
        assert (DOCS / name).is_file(), name
