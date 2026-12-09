"""The causal processing pipeline up to the cardiac cycles (TD-05, TD-30).

    chunk -> CausalFilter -> QualityAssessor (blocks) -> RPeakDetector -> CycleBuilder
                                                                      \\-> GapMonitor (no beat for longer than gap_max_s)

One object serves training, evaluation and the live stream, so the three cannot drift apart (TD-05). The phase
transformation and the features are added here in Phase 4; nothing for them exists yet.

The reference amplitudes `scale` (robust scale of a normal reference segment, see `FrozenNormalizer.from_reference`) and
`qrs_height` (median R height of the same segment) come from `compute_reference` and are given by the caller: in training it comes from the first normal seconds of a record, in the live system from the
calibration profile (Phase 7). The pipeline does not look at the future: what it returns for the first n samples
does not depend on later samples, and the result does not depend on how the input is cut into chunks (tests).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ecg_phase_ai.config import AppConfig
from ecg_phase_ai.cycle_analysis import Cycle, CycleBuilder, GapMonitor, RPeak, RPeakDetector, RPeakGap
from ecg_phase_ai.preprocessing import BlockQuality, CausalFilter, PreprocessingError, QualityAssessor


@dataclass(frozen=True)
class PipelineOutput:
    """What one chunk produced. Indices are absolute sample numbers of the stream."""

    start: int  # absolute index of the first sample of the chunk
    signal: np.ndarray  # filtered chunk (the same length as the input chunk)
    bad: np.ndarray  # True where the input was NaN/Inf
    blocks: list[BlockQuality]  # quality blocks completed by this chunk
    beats: list[RPeak]  # R peaks decided by this chunk
    cycles: list[Cycle]  # cycles completed by this chunk
    gaps: list[RPeakGap]  # stretches without a beat longer than rpeak.gap_max_s closed by this chunk
    gap_open: bool  # True while the time since the last beat exceeds rpeak.gap_max_s (at the end of this chunk)


class Pipeline:
    """Streaming pipeline: `process(chunk)` -> `PipelineOutput`."""

    def __init__(self, config: AppConfig, fs: float | None = None, *, scale: float, qrs_height: float) -> None:
        self.config = config
        self.fs = float(config.signal.sampling_rate_hz if fs is None else fs)
        if not (np.isfinite(self.fs) and self.fs > 0):
            raise PreprocessingError(f"sampling rate must be positive, got {self.fs!r}")
        self.scale = float(scale)
        self.qrs_height = float(qrs_height)
        self._filter = CausalFilter(config.preprocessing, self.fs)
        self._quality = QualityAssessor(config.preprocessing, self.fs, self.scale, qrs_height=self.qrs_height)  # checks both
        self._detector = RPeakDetector(config.rpeak, self.fs)
        self._cycles = CycleBuilder()
        self._gaps = GapMonitor(config.rpeak, self.fs)
        self._total = 0

    def reset(self) -> None:
        """Forget the past: the next chunk starts a new stream at sample 0."""
        self._filter.reset()
        self._quality.reset()
        self._detector.reset()
        self._cycles.reset()
        self._gaps.reset()
        self._total = 0

    @property
    def samples_seen(self) -> int:
        return self._total

    def process(self, chunk) -> PipelineOutput:
        x = np.asarray(chunk, dtype=np.float64)
        if x.ndim != 1:
            raise PreprocessingError(f"a chunk must be one-dimensional, got shape {x.shape}")
        start = self._total
        filtered = self._filter.process(x)
        blocks = self._quality.process(filtered.raw, filtered.bad)
        beats = self._detector.process(filtered.raw)
        cycles = self._cycles.process(beats)
        self._total += len(x)
        gaps = self._gaps.process(beats, self._total)
        return PipelineOutput(start, filtered.signal, filtered.bad, blocks, beats, cycles, gaps, self._gaps.open)
