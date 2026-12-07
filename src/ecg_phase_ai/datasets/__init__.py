"""Datasets: synthetic records on disk, loading, splits by record (see docs/ARCHITECTURE.md, section 3).

MIT-BIH and WFDB loaders are added in Phase 3.
"""

from .io import (
    SCHEMA_VERSION,
    DatasetError,
    LoadedRecord,
    load_manifest,
    load_record,
    load_splits,
    read_csv_record,
    save_record,
    signal_sha256,
    verify_dataset,
)
from .synthetic import SPLITS, assign_splits, build_dataset, split_counts

__all__ = [
    "SCHEMA_VERSION",
    "SPLITS",
    "DatasetError",
    "LoadedRecord",
    "assign_splits",
    "build_dataset",
    "load_manifest",
    "load_record",
    "load_splits",
    "read_csv_record",
    "save_record",
    "signal_sha256",
    "split_counts",
    "verify_dataset",
]
