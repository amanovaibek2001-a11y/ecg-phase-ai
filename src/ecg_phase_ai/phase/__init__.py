"""Phase representation (SRS 7): causal Hilbert transformer and its offline reference."""

from .hilbert import CausalHilbert, HilbertOutput, PhaseError, analytic_reference, design_hilbert

__all__ = ["CausalHilbert", "HilbertOutput", "PhaseError", "analytic_reference", "design_hilbert"]
