"""Signal quality per block (SRS 6.4, TD-24).

The goal is to tell a technical failure from a physiological anomaly: a block with a bad quality flag must not
produce ANOMALY (SIGNAL QUALITY ERROR instead, ARCHITECTURE section 7). Four checks on the raw signal:

    flat    a share of short sub-windows has almost no variation (signal lost)
    clipped a run of consecutive samples exactly equal to the block's maximum or minimum (saturation: the signal sits on a rail)
    noisy   rms of the part of the signal above `lowpass_hz` is large (muscle noise, mains interference)
    gaps    NaN/Inf samples in the block

Amplitudes are relative to reference amplitudes, so thresholds do not depend on the units of the recording: `scale`
(robust scale of the reference segment, from the frozen normalizer) for the flat check and `qrs_height` (median R height of
the same segment) for the noise check. On real recordings the robust scale does not follow the QRS height (MIT-BIH, step 3.6),
so noise relative to it flagged most normal blocks; relative to the R height it does not. Slow baseline wander is not a quality problem here: the high-pass filter
removes it. Checks that need R peaks (RR plausibility, spread of peak amplitudes) are added with the pipeline.

Blocks are fixed intervals counted from sample 0, so the result does not depend on the chunk size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

from ecg_phase_ai.config import PreprocessingConfig

from .filters import PreprocessingError

REASONS = ("flat", "clipped", "noisy", "gaps")


def extreme_run(x: np.ndarray) -> int:
    """Longest run of consecutive samples exactly equal to the maximum or to the minimum of x."""
    best = 0
    for mask in (x == x.max(), x == x.min()):
        padded = np.concatenate(([False], mask, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        if len(edges):
            best = max(best, int(np.max(edges[1::2] - edges[::2])))
    return best


@dataclass(frozen=True)
class BlockQuality:
    """Quality of one block: samples [start_sample, end_sample)."""

    start_sample: int
    end_sample: int
    flat_fraction: float
    clip_run: int  # longest run of consecutive samples equal to the block maximum or minimum
    hf_qrs: float  # rms above lowpass_hz divided by the reference R height
    gap_fraction: float
    reasons: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.reasons


class QualityAssessor:
    """Streaming quality check. `process(raw, bad)` returns the blocks completed by this chunk."""

    def __init__(self, config: PreprocessingConfig, fs: float, scale: float, *, qrs_height: float) -> None:
        if not (np.isfinite(fs) and fs > 0):
            raise PreprocessingError(f"sampling rate must be positive, got {fs!r}")
        if not (np.isfinite(scale) and scale > 0):
            raise PreprocessingError(f"reference amplitude must be positive, got {scale!r}")
        if not (np.isfinite(qrs_height) and qrs_height > 0):
            raise PreprocessingError(f"reference R height must be positive, got {qrs_height!r}")
        if config.lowpass_hz >= fs / 2.0:
            raise PreprocessingError("lowpass_hz must stay below the Nyquist frequency")
        self.config = config
        self.fs = float(fs)
        self.scale = float(scale)
        self.qrs_height = float(qrs_height)
        self.block = int(round(config.quality_block_s * fs))
        self.sub = int(round(config.quality_sub_window_s * fs))
        self.clip_run_min = max(2, int(np.ceil(config.quality_clip_run_s * fs - 1e-9)))
        if self.sub < 2 or self.block < self.sub:
            raise PreprocessingError("quality block / sub-window are too short for this sampling rate")
        self._hf_sos = sps.butter(4, config.lowpass_hz, btype="highpass", output="sos", fs=fs)
        self.reset()

    def reset(self) -> None:
        self._raw = np.empty(0)
        self._bad = np.empty(0, dtype=bool)
        self._hf = np.empty(0)
        self._zi: np.ndarray | None = None

        self._start = 0  # sample index of the first buffered sample

    def process(self, raw, bad) -> list[BlockQuality]:
        raw = np.asarray(raw, dtype=np.float64)
        bad = np.asarray(bad, dtype=bool)
        if raw.ndim != 1 or raw.shape != bad.shape:
            raise PreprocessingError("raw and bad must be one-dimensional arrays of the same length")
        if not np.all(np.isfinite(raw)):
            raise PreprocessingError("raw must be finite: pass the held values from CausalFilter (FilterOutput.raw)")
        if len(raw) == 0:
            return []
        if self._zi is None:
            self._zi = sps.sosfilt_zi(self._hf_sos) * raw[0]
        hf, self._zi = sps.sosfilt(self._hf_sos, raw, zi=self._zi)

        self._raw = np.concatenate((self._raw, raw))
        self._bad = np.concatenate((self._bad, bad))
        self._hf = np.concatenate((self._hf, hf))

        blocks = []
        while len(self._raw) >= self.block:
            blocks.append(self._evaluate(self._raw[: self.block], self._bad[: self.block], self._hf[: self.block]))
            self._raw, self._bad, self._hf = self._raw[self.block :], self._bad[self.block :], self._hf[self.block :]
            self._start += self.block
        return blocks

    def _evaluate(self, x: np.ndarray, bad: np.ndarray, hf: np.ndarray) -> BlockQuality:
        cfg = self.config
        gap_fraction = float(np.mean(bad))

        n_sub = len(x) // self.sub
        sub_std = x[: n_sub * self.sub].reshape(n_sub, self.sub).std(axis=1) / self.scale
        flat_fraction = float(np.mean(sub_std < cfg.quality_flat_std_rel))

        span = float(x.max() - x.min())
        if span <= cfg.quality_flat_std_rel * self.scale:  # a (nearly) flat block has no meaningful extremes
            clip_run = 0
        else:
            clip_run = extreme_run(x)

        hf_qrs = float(np.sqrt(np.mean(hf**2)) / self.qrs_height)

        reasons = []
        if flat_fraction >= cfg.quality_flat_fraction_min:
            reasons.append("flat")
        if clip_run >= self.clip_run_min:
            reasons.append("clipped")
        if hf_qrs > cfg.quality_hf_qrs_max:
            reasons.append("noisy")
        if gap_fraction > cfg.quality_gap_fraction_max:
            reasons.append("gaps")
        return BlockQuality(self._start, self._start + self.block, flat_fraction, clip_run, hf_qrs, gap_fraction, tuple(reasons))
