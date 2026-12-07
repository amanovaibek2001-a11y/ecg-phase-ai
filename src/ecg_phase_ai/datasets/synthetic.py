"""Building a synthetic dataset on disk (step 2.5; SRS 4.5, 5.4)."""

from __future__ import annotations

import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import scipy

import ecg_phase_ai
from ecg_phase_ai.config import DATASET_KINDS, AppConfig, config_to_dict
from ecg_phase_ai.generator import GeneratorError, generate_record

from .io import SCHEMA_VERSION, DatasetError, save_record

SPLITS = ("train", "val", "test")


def split_counts(n: int, fractions: Mapping[str, float]) -> dict[str, int]:
    """Numbers of records per split (largest remainder); every split with a positive share gets one if possible."""
    raw = {name: n * fractions[name] for name in SPLITS}
    counts = {name: int(np.floor(value)) for name, value in raw.items()}
    leftover = n - sum(counts.values())
    for name in sorted(SPLITS, key=lambda k: raw[k] - counts[k], reverse=True)[:leftover]:
        counts[name] += 1
    positive = [name for name in SPLITS if fractions[name] > 0]
    if n >= len(positive):
        for name in positive:
            while counts[name] == 0:
                donor = max(SPLITS, key=lambda k: counts[k])
                counts[donor] -= 1
                counts[name] += 1
    return counts


def assign_splits(ids_by_kind: Mapping[str, list[str]], fractions: Mapping[str, float], master_seed: int) -> dict[str, str]:
    """Split BY RECORD, separately inside every kind, reproducibly from the master seed."""
    rng = np.random.default_rng(np.random.SeedSequence([int(master_seed), 99]))
    assignment: dict[str, str] = {}
    for kind in DATASET_KINDS:
        ids = list(ids_by_kind.get(kind, []))
        order = rng.permutation(len(ids))
        counts = split_counts(len(ids), fractions)
        position = 0
        for name in SPLITS:
            for i in order[position : position + counts[name]]:
                assignment[ids[int(i)]] = name
            position += counts[name]
    return assignment


def build_dataset(
    config: AppConfig,
    out_dir: str | Path,
    *,
    counts: Mapping[str, int] | None = None,
    duration_s: float | None = None,
    master_seed: int | None = None,
    csv: bool | None = None,
    force: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Generate all records, split them by record and write the dataset; returns the manifest."""
    d = config.dataset
    counts = dict(d.records if counts is None else {**d.records, **counts})
    unknown = sorted(set(counts) - set(DATASET_KINDS))
    if unknown:
        raise GeneratorError(f"unknown dataset kinds {unknown}; known: {list(DATASET_KINDS)}")
    if any(int(v) != v or v < 0 for v in counts.values()):
        raise GeneratorError(f"record counts must be integers >= 0, got {counts}")
    master = d.master_seed if master_seed is None else int(master_seed)
    duration = d.duration_s if duration_s is None else float(duration_s)
    csv = d.csv_export if csv is None else csv

    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not force:
            raise DatasetError(f"{out_dir} is not empty; use force=True (--force) to replace it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids_by_kind: dict[str, list[str]] = {kind: [] for kind in DATASET_KINDS}
    generated = {}
    for kind in DATASET_KINDS:
        for index in range(int(counts[kind])):
            record = generate_record(config, kind, index, master_seed=master, duration_s=duration)
            generated[record.record_id] = record
            ids_by_kind[kind].append(record.record_id)
        if progress:
            progress(f"{kind}: {counts[kind]} records generated")

    assignment = assign_splits(ids_by_kind, d.split, master)
    summaries = {}
    for kind in DATASET_KINDS:
        summaries[kind] = {"n_records": len(ids_by_kind[kind]), "record_ids": ids_by_kind[kind]}
        for rid in ids_by_kind[kind]:
            save_record(out_dir, generated[rid], assignment[rid], csv=csv)

    splits = {name: sorted(rid for rid, part in assignment.items() if part == name) for name in SPLITS}
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    snapshot = config_to_dict(config)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "synthetic ECG dataset (stylized model, not recordings)",
        "master_seed": master,
        "duration_s": duration,
        "fs": config.signal.sampling_rate_hz,
        "csv": bool(csv),
        "sets": summaries,
        "n_records": len(assignment),
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "config": {key: snapshot[key] for key in ("signal", "generator", "anomalies", "artifacts", "dataset")},
        "versions": {
            "ecg_phase_ai": ecg_phase_ai.__version__,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "dataset.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")  # last
    return manifest
