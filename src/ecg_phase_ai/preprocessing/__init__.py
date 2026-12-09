"""Causal preprocessing (SRS 6): filters, normalization, signal quality."""

from .filters import CausalFilter, FilterOutput, PreprocessingError, design_sos, frequency_response, offline_reference
from .quality import REASONS, BlockQuality, QualityAssessor, extreme_run
from .normalization import FrozenNormalizer, RollingNormalizer, robust_center_scale

__all__ = [
    "REASONS",
    "BlockQuality",
    "QualityAssessor",
    "CausalFilter",
    "FilterOutput",
    "FrozenNormalizer",
    "PreprocessingError",
    "RollingNormalizer",
    "design_sos",
    "extreme_run",
    "frequency_response",
    "offline_reference",
    "robust_center_scale",
]
