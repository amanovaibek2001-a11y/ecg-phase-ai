"""Amplitude, phase and instantaneous frequency of the analytic signal, with a mask (SRS 7.1; step 4.3).

From the in-phase and quadrature components I, Q of `CausalHilbert`:

    A = sqrt(I^2 + Q^2)                amplitude
    phi = atan2(Q, I)                  phase, wrapped to (-pi, pi]
    unwrapped                          continuous phase: the sum of the wrapped differences of consecutive samples
    f = fs / (2 pi) * d(unwrapped)     instantaneous frequency in Hz (a difference of consecutive samples)

The phase of a broadband ECG is not defined where the amplitude is close to zero (the arrow of the "clock" is too short).
Nothing is invented there: values are always computed, and `valid` tells where the amplitude is at least
`mask_min_amplitude` * the reference R height (the height of the R peaks of the reference segment of the FILTERED signal, from
`pipeline.compute_reference`). `frequency_valid` is True where the sample and the previous one are both valid. A consumer must
use the masks. The first sample of a stream has no previous one: its frequency is NaN and `frequency_valid` is False.

Everything uses the past only, so the result does not depend on how the stream is cut into chunks (the unwrapping carries the
last wrapped phase and the unwrapped phase between chunks). The unwrapped phase is a running sum: it grows without bound with
time (about 2 pi f t), so features must use differences within a cycle, not its absolute value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ecg_phase_ai.config import PhaseConfig

from .hilbert import CausalHilbert, HilbertOutput, PhaseError


@dataclass(frozen=True)
class PhaseOutput:
    """Components and derived quantities for the output times start, start + 1, ... (arrays of one length)."""

    start: int
    i: np.ndarray
    q: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray  # wrapped, (-pi, pi]
    unwrapped: np.ndarray
    frequency_hz: np.ndarray  # NaN for the first sample of the stream
    valid: np.ndarray  # bool: amplitude >= mask_min_amplitude * reference amplitude
    frequency_valid: np.ndarray  # bool: this and the previous sample are valid


def _wrap(a):
    """Wrap angle differences to (-pi, pi]."""
    return np.pi - np.mod(np.pi - a, 2.0 * np.pi)


def _check_reference(reference_amplitude: float) -> float:
    if not (np.isfinite(reference_amplitude) and reference_amplitude > 0):
        raise PhaseError(f"the reference amplitude must be positive, got {reference_amplitude!r}")
    return float(reference_amplitude)


def _compute(start, i, q, fs, threshold, previous):
    """The core: `previous` = (last wrapped phase, last unwrapped phase, last valid) or None at the start of a stream."""
    amplitude = np.hypot(i, q)
    phase = np.arctan2(q, i)
    valid = amplitude >= threshold
    n = len(phase)
    if previous is None:
        before = np.empty(n)
        before[0] = phase[0]  # the first sample: no difference, the unwrapped phase starts at its wrapped value
        before[1:] = phase[:-1]
        d = _wrap(phase - before)
        d[0] = 0.0
        base = phase[0]
        valid_before = np.concatenate([[False], valid[:-1]])
        first_nan = True
    else:
        last_phase, last_unwrapped, last_valid = previous
        before = np.concatenate([[last_phase], phase[:-1]])
        d = _wrap(phase - before)
        base = last_unwrapped
        valid_before = np.concatenate([[last_valid], valid[:-1]])
        first_nan = False
    unwrapped = base + np.cumsum(d)
    frequency = fs / (2.0 * np.pi) * d
    if first_nan:
        frequency[0] = np.nan
    frequency_valid = valid & valid_before
    state = (float(phase[-1]), float(unwrapped[-1]), bool(valid[-1]))
    return PhaseOutput(start, i, q, amplitude, phase, unwrapped, frequency, valid, frequency_valid), state


def phase_from_iq(i, q, fs: float, reference_amplitude: float, mask_min_amplitude: float = 0.1, start: int = 0) -> PhaseOutput:
    """The same quantities for a whole signal at once (offline; used with `analytic_reference` and as the oracle of the streaming class)."""
    i, q = np.asarray(i, dtype=np.float64), np.asarray(q, dtype=np.float64)
    if i.ndim != 1 or i.shape != q.shape or len(i) == 0:
        raise PhaseError("I and Q must be one-dimensional arrays of the same non-zero length")
    if not (np.isfinite(fs) and fs > 0):
        raise PhaseError(f"sampling rate must be positive, got {fs!r}")
    if not (np.all(np.isfinite(i)) and np.all(np.isfinite(q))):
        raise PhaseError("I and Q must be finite")
    out, _ = _compute(start, i, q, float(fs), mask_min_amplitude * _check_reference(reference_amplitude), None)
    return out


class CausalPhase:
    """Streaming phase representation: `CausalHilbert` followed by the quantities above, chunk by chunk."""

    def __init__(self, config: PhaseConfig, fs: float, reference_amplitude: float) -> None:
        self.config = config
        self.fs = float(fs)
        self.reference_amplitude = _check_reference(reference_amplitude)
        self.threshold = config.mask_min_amplitude * self.reference_amplitude
        self.hilbert = CausalHilbert(config, fs)
        self.reset()

    @property
    def delay(self) -> int:
        return self.hilbert.delay

    @property
    def settled_from(self) -> int:
        return self.hilbert.settled_from

    def reset(self) -> None:
        self.hilbert.reset()
        self._state = None

    def process(self, chunk) -> PhaseOutput:
        out: HilbertOutput = self.hilbert.process(chunk)
        if len(out.i) == 0:
            empty = np.zeros(0)
            return PhaseOutput(out.start, empty, empty, empty, empty, empty, empty, np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))
        result, self._state = _compute(out.start, out.i, out.q, self.fs, self.threshold, self._state)
        return result
