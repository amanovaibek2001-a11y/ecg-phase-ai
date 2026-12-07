"""Ground-truth labels and the injection log (SRS 4.2).

Two independent axes (TD-06): `kind` (normal / pathology / artifact) and `severity`.
An artifact is NOT an anomaly of the heart: it belongs to the signal-quality channel.
Every injected event is logged with exact boundaries and its parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

KIND_CODES = {"normal": 0, "pathology": 1, "artifact": 2}
SEVERITY_CODES = {"none": 0, "mild": 1, "moderate": 2, "severe": 3}
TYPE_CODES: dict[str, int] = {
    "none": 0,
    "rr_change": 1,
    "premature_beat": 2,
    "qrs_amplitude": 3,
    "qrs_morphology": 4,
    "st_change": 5,
    "missing_component": 6,
    # technical artifacts (kind = artifact), codes from 101
    "baseline_wander": 101,
    "powerline": 102,
    "muscle_noise": 103,
    "dropout": 104,
    "saturation": 105,
}


@dataclass(frozen=True)
class InjectedEvent:
    """One injected event; samples are [start_sample, end_sample), beats are inclusive indices."""

    event_id: int  # 1, 2, ... within the record (0 means "no event" in the label arrays)
    kind: str
    anomaly_type: str
    severity: str
    first_beat: int | None
    last_beat: int | None
    start_sample: int
    end_sample: int
    start_s: float
    end_s: float
    params: dict[str, Any] = field(default_factory=dict)
    is_injected: bool = True  # always true for synthetic data (SRS 23.3)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Labels:
    """Per-sample labels: codes in KIND_CODES / TYPE_CODES / SEVERITY_CODES, event ids from 1."""

    kind: np.ndarray  # int8
    anomaly_type: np.ndarray  # int16
    severity: np.ndarray  # int8
    event_id: np.ndarray  # int16

    @property
    def n_samples(self) -> int:
        return len(self.kind)


def build_labels(n_samples: int, events: Sequence[InjectedEvent]) -> Labels:
    kind = np.zeros(n_samples, dtype=np.int8)
    anomaly_type = np.zeros(n_samples, dtype=np.int16)
    severity = np.zeros(n_samples, dtype=np.int8)
    event_id = np.zeros(n_samples, dtype=np.int16)
    for event in events:
        sl = slice(event.start_sample, min(event.end_sample, n_samples))
        kind[sl] = KIND_CODES[event.kind]
        anomaly_type[sl] = TYPE_CODES[event.anomaly_type]
        severity[sl] = SEVERITY_CODES[event.severity]
        event_id[sl] = event.event_id
    return Labels(kind=kind, anomaly_type=anomaly_type, severity=severity, event_id=event_id)
