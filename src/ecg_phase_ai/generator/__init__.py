"""Synthetic ECG generator (see docs/ARCHITECTURE.md, section 3; SRS section 4)."""

from .ecgsyn import (
    BASE_A,
    BASE_B,
    WAVES,
    EcgSimulation,
    GeneratorError,
    Morphology,
    hr_modulation,
    simulate_ecg,
)
from .artifacts import ARTIFACT_TYPES, add_artifacts, add_background_noise, generate_artifact_ecg
from .anomalies import PATHOLOGY_TYPES, BeatPlan, apply_anomaly
from .anomalous import AnnotatedEcg, generate_anomalous_ecg
from .labels import KIND_CODES, SEVERITY_CODES, TYPE_CODES, InjectedEvent, Labels, build_labels
from .normal import build_plan, constant_rr_plan, cover_prefix, generate_normal_ecg
from .records import GeneratedRecord, RecordProfile, draw_profile, generate_record, record_id, record_seed
from .rhythm import rr_plan, rr_series, rr_spectrum, rr_summary

__all__ = [
    "GeneratedRecord",
    "RecordProfile",
    "draw_profile",
    "generate_record",
    "record_id",
    "record_seed",
    "ARTIFACT_TYPES",
    "add_artifacts",
    "add_background_noise",
    "generate_artifact_ecg",
    "KIND_CODES",
    "PATHOLOGY_TYPES",
    "SEVERITY_CODES",
    "TYPE_CODES",
    "AnnotatedEcg",
    "BeatPlan",
    "InjectedEvent",
    "Labels",
    "apply_anomaly",
    "build_labels",
    "build_plan",
    "cover_prefix",
    "generate_anomalous_ecg",
    "BASE_A",
    "BASE_B",
    "WAVES",
    "EcgSimulation",
    "GeneratorError",
    "Morphology",
    "constant_rr_plan",
    "generate_normal_ecg",
    "hr_modulation",
    "rr_plan",
    "rr_series",
    "rr_spectrum",
    "rr_summary",
    "simulate_ecg",
]
