"""Saving and loading synthetic records: NPZ (signal + labels), JSON (metadata), CSV (optional) (SRS 4.6).

Layout of a dataset directory:

    dataset.json            manifest: parameters, configuration snapshot, list of records (written last)
    splits.json             record ids of train / val / test (the split is made by record)
    records/<id>.npz        signal (float32) and per-sample labels, R peaks, cycle boundaries
    records/<id>.json       metadata of the record: parameters, injection log, checksum
    records/<id>.csv        optional text copy of the signal and labels
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ecg_phase_ai.generator.labels import InjectedEvent, Labels
from ecg_phase_ai.generator.records import GeneratedRecord

SCHEMA_VERSION = 1


class DatasetError(RuntimeError):
    """A dataset on disk is missing, incomplete or inconsistent."""


@dataclass(frozen=True)
class LoadedRecord:
    record_id: str
    signal: np.ndarray  # float32
    fs: float
    labels: Labels
    r_samples: np.ndarray
    beat_bounds_s: np.ndarray
    rr_s: np.ndarray
    metadata: dict[str, Any]
    events: tuple[InjectedEvent, ...]

    @property
    def split(self) -> str:
        return self.metadata["split"]

    @property
    def kind(self) -> str:
        return self.metadata["kind"]


def signal_sha256(signal: np.ndarray) -> str:
    """Checksum of the stored samples (little-endian float32), independent of the NPZ compression."""
    return hashlib.sha256(np.ascontiguousarray(signal, dtype="<f4").tobytes()).hexdigest()


def _paths(dataset_dir: Path, rid: str) -> dict[str, Path]:
    base = dataset_dir / "records"
    return {"npz": base / f"{rid}.npz", "json": base / f"{rid}.json", "csv": base / f"{rid}.csv"}


def save_record(dataset_dir: str | Path, record: GeneratedRecord, split: str, *, csv: bool = False) -> dict[str, Any]:
    """Write one record (NPZ + JSON, optionally CSV) and return its metadata."""
    dataset_dir = Path(dataset_dir)
    paths = _paths(dataset_dir, record.record_id)
    paths["npz"].parent.mkdir(parents=True, exist_ok=True)
    a = record.annotated
    sim = a.simulation
    signal = sim.signal.astype(np.float32)

    np.savez_compressed(
        paths["npz"],
        signal=signal,
        fs=np.float64(sim.fs),
        kind=a.labels.kind,
        anomaly_type=a.labels.anomaly_type,
        severity=a.labels.severity,
        event_id=a.labels.event_id,
        r_samples=sim.r_samples.astype(np.int32),
        beat_bounds_s=sim.beat_bounds_s,
        rr_s=sim.rr_s,
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "record_id": record.record_id,
        "kind": record.kind,
        "split": split,
        "index": record.index,
        "seed": record.seed,
        "severity": record.severity,
        "fs": sim.fs,
        "n_samples": int(len(signal)),
        "duration_s": len(signal) / sim.fs,
        "profile": record.profile.__dict__.copy(),
        "background_noise_rms": a.background_noise_rms,
        "n_events_requested": record.n_events_requested,
        "n_events": len(a.events),
        "events": [e.to_dict() for e in a.events],
        "signal_sha256": signal_sha256(signal),
        "files": {"npz": paths["npz"].name, "csv": paths["csv"].name if csv else None},
        "synthetic": True,
    }
    paths["json"].write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    if csv:
        n = len(signal)
        table = np.column_stack(
            [np.arange(n), np.arange(n) / sim.fs, signal, a.labels.kind, a.labels.anomaly_type, a.labels.severity, a.labels.event_id]
        )
        np.savetxt(
            paths["csv"],
            table,
            delimiter=",",
            header="sample,time_s,signal,kind,anomaly_type,severity,event_id",
            comments="",
            fmt=["%d", "%.6f", "%.7g", "%d", "%d", "%d", "%d"],
        )
    return metadata


def load_record(dataset_dir: str | Path, record_id: str) -> LoadedRecord:
    dataset_dir = Path(dataset_dir)
    paths = _paths(dataset_dir, record_id)
    if not paths["npz"].exists() or not paths["json"].exists():
        raise DatasetError(f"record {record_id!r} not found in {dataset_dir}")
    metadata = json.loads(paths["json"].read_text(encoding="utf-8"))
    with np.load(paths["npz"]) as data:
        labels = Labels(
            kind=data["kind"], anomaly_type=data["anomaly_type"], severity=data["severity"], event_id=data["event_id"]
        )
        loaded = LoadedRecord(
            record_id=record_id,
            signal=data["signal"],
            fs=float(data["fs"]),
            labels=labels,
            r_samples=data["r_samples"],
            beat_bounds_s=data["beat_bounds_s"],
            rr_s=data["rr_s"],
            metadata=metadata,
            events=tuple(InjectedEvent(**e) for e in metadata["events"]),
        )
    return loaded


def read_csv_record(path: str | Path) -> dict[str, np.ndarray]:
    """Read a CSV written by `save_record(..., csv=True)` into arrays."""
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    names = ("sample", "time_s", "signal", "kind", "anomaly_type", "severity", "event_id")
    return {name: table[:, i] for i, name in enumerate(names)}


def load_manifest(dataset_dir: str | Path) -> dict[str, Any]:
    path = Path(dataset_dir) / "dataset.json"
    if not path.exists():
        raise DatasetError(f"{path} not found: the dataset is missing or its generation did not finish")
    return json.loads(path.read_text(encoding="utf-8"))


def load_splits(dataset_dir: str | Path) -> dict[str, list[str]]:
    return json.loads((Path(dataset_dir) / "splits.json").read_text(encoding="utf-8"))


def verify_dataset(dataset_dir: str | Path) -> list[str]:
    """Check a dataset on disk. Returns a list of problems (empty = everything is consistent)."""
    dataset_dir = Path(dataset_dir)
    problems: list[str] = []
    try:
        manifest = load_manifest(dataset_dir)
        splits = load_splits(dataset_dir)
    except (DatasetError, FileNotFoundError) as exc:
        return [str(exc)]

    ids = [rid for kind in manifest["sets"].values() for rid in kind["record_ids"]]
    if len(set(ids)) != len(ids):
        problems.append("duplicate record ids")
    assigned = [rid for part in splits.values() for rid in part]
    if len(set(assigned)) != len(assigned):
        problems.append("a record is listed in more than one split")
    if sorted(assigned) != sorted(ids):
        problems.append("splits.json does not cover exactly the records of the manifest")

    seeds = set()
    for rid in ids:
        try:
            record = load_record(dataset_dir, rid)
        except DatasetError as exc:
            problems.append(str(exc))
            continue
        if signal_sha256(record.signal) != record.metadata["signal_sha256"]:
            problems.append(f"{rid}: checksum of the signal does not match")
        if len(record.signal) != record.metadata["n_samples"] or record.labels.n_samples != len(record.signal):
            problems.append(f"{rid}: lengths of signal and labels differ")
        if record.metadata["seed"] in seeds:
            problems.append(f"{rid}: seed is not unique")
        seeds.add(record.metadata["seed"])
        for part, members in splits.items():
            if rid in members and record.metadata["split"] != part:
                problems.append(f"{rid}: split in the record file differs from splits.json")
    return problems
