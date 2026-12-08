"""Datasets: synthetic records on disk, loading, splits by record (see docs/ARCHITECTURE.md, section 3).

MIT-BIH: see `mitbih.py` (step 3.4).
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
from .mitbih import (
    MitbihRecord,
    build_protocol,
    label_windows,
    load_mitbih_record,
    load_protocol,
    record_stats,
    save_protocol,
    verify_protocol,
    window_label,
)
from .synthetic import SPLITS, assign_splits, build_dataset, split_counts

__all__ = [
    "SCHEMA_VERSION",
    "SPLITS",
    "DatasetError",
    "LoadedRecord",
    "MitbihRecord",
    "assign_splits",
    "build_dataset",
    "build_protocol",
    "label_windows",
    "load_mitbih_record",
    "load_protocol",
    "record_stats",
    "save_protocol",
    "verify_protocol",
    "window_label",
    "load_manifest",
    "load_record",
    "load_splits",
    "read_csv_record",
    "save_record",
    "signal_sha256",
    "split_counts",
    "verify_dataset",
]
