"""Module 'pipeline' (see docs/ARCHITECTURE.md, section 3): causal processing up to the cardiac cycles. Phase and features: Phase 4."""

from .pipeline import Pipeline, PipelineOutput
from .reference import MIN_REFERENCE_BEATS, Reference, compute_reference

__all__ = ["MIN_REFERENCE_BEATS", "Pipeline", "PipelineOutput", "Reference", "compute_reference"]
