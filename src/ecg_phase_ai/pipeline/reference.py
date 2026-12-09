"""Reference amplitudes of a record (step 3.6): what the quality check measures amplitudes against.

    scale        robust scale (1.4826 MAD) of the filtered reference segment (FrozenNormalizer): the flat check
    qrs_height   median height of the R peaks detected in the same segment: the noise check

The reference segment is the first normal seconds of a record (training) or the calibration recording (live, Phase 7).
On real records the robust scale does not follow the QRS height (MIT-BIH: scale / R from 0.03 to 0.28), so noise is
measured against the R height.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ecg_phase_ai.config import AppConfig
from ecg_phase_ai.cycle_analysis import RPeakDetector, peak_amplitudes
from ecg_phase_ai.preprocessing import CausalFilter, FrozenNormalizer, PreprocessingError

MIN_REFERENCE_BEATS = 5


@dataclass(frozen=True)
class Reference:
    scale: float
    qrs_height: float
    n_beats: int


def compute_reference(config: AppConfig, fs: float, reference_signal) -> Reference:
    """Reference amplitudes from a reference segment of the raw signal (unfiltered, in the units of the recording)."""
    out = CausalFilter(config.preprocessing, fs).process(np.asarray(reference_signal, dtype=np.float64))
    scale = FrozenNormalizer.from_reference(out.signal).scale
    beats = np.array(sorted({b.sample for b in RPeakDetector(config.rpeak, fs).process(out.raw)}), dtype=int)
    if len(beats) < MIN_REFERENCE_BEATS:
        raise PreprocessingError(f"the reference segment has {len(beats)} R peaks, at least {MIN_REFERENCE_BEATS} are needed")
    height = float(np.median(peak_amplitudes(out.signal, beats, fs)))
    if not np.isfinite(height) or height <= 0:
        raise PreprocessingError("the reference R height is not positive")
    return Reference(scale=float(scale), qrs_height=height, n_beats=len(beats))
