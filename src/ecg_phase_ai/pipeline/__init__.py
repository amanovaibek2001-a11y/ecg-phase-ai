"""Module 'pipeline' (see docs/ARCHITECTURE.md, section 3): causal processing up to the cardiac cycles and the phase features of the cycles."""

from .phase_features import (
    VARIANTS,
    PhaseFeaturePipeline,
    PhaseFeatureTable,
    compute_phase_reference,
    extract_record_features,
    load_phase_features,
    save_phase_features,
)
from .pipeline import Pipeline, PipelineOutput
from .reference import MIN_REFERENCE_BEATS, Reference, compute_reference

__all__ = [
    "VARIANTS",
    "MIN_REFERENCE_BEATS",
    "PhaseFeaturePipeline",
    "PhaseFeatureTable",
    "Pipeline",
    "PipelineOutput",
    "Reference",
    "compute_phase_reference",
    "compute_reference",
    "extract_record_features",
    "load_phase_features",
    "save_phase_features",
]
