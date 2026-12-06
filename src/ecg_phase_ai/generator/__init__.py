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
from .normal import constant_rr_plan, generate_normal_ecg
from .rhythm import rr_plan, rr_series, rr_spectrum, rr_summary

__all__ = [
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
