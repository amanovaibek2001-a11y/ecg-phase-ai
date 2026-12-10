"""Phase representation (SRS 7): causal Hilbert transformer, amplitude / phase / frequency with a mask, variants V1-V3, offline reference."""

from .analytic import CausalPhase, PhaseOutput, phase_from_iq
from .cycle_features import FEATURE_NAMES, N_FEATURES, CycleFeatureExtractor, CycleFeatures, cycle_features
from .hilbert import CausalHilbert, HilbertOutput, PhaseError, analytic_reference, design_hilbert
from .variants import CausalPhaseVariant, CyclePhaseBuilder, CycleSegment, NarrowBand, phase_reference_amplitude

__all__ = [
    "CycleFeatureExtractor",
    "CycleFeatures",
    "FEATURE_NAMES",
    "N_FEATURES",
    "cycle_features",
    "CausalHilbert",
    "CausalPhase",
    "CausalPhaseVariant",
    "CyclePhaseBuilder",
    "CycleSegment",
    "HilbertOutput",
    "NarrowBand",
    "PhaseError",
    "PhaseOutput",
    "analytic_reference",
    "design_hilbert",
    "phase_from_iq",
    "phase_reference_amplitude",
]
