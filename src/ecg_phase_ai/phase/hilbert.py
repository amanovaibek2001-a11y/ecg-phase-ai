"""Causal Hilbert transformer (SRS 7.1-7.3; TD-05; step 4.1).

The analytic signal is z = x + j H{x}. Here H{x} is made by a type III FIR filter (odd length L, antisymmetric,
zero at even offsets): the ideal response h[k] = 2 / (pi k) for odd k, multiplied by a window. A causal FIR can only
look at the past, so its output lags the input by the group delay D = (L - 1) / 2 samples. The in-phase component
is the input delayed by the same D, so I and Q describe the same moment:

    I[m] = x[m],   Q[m] = H{x}[m]      (m = n - D: the output for time m is ready when sample n = m + D has arrived)

Consequences, all visible to the caller:
* the last D input samples have no output yet (nothing is "flushed": the future does not exist in a stream);
* the first D outputs (`m < settled_from`) use history before the start of the signal, which is taken as zeros,
  so they are distorted and must not be trusted;
* the result does not depend on how the signal is cut into chunks, and the output at time m does not depend on
  samples after m + D.

`analytic_reference` (scipy, FFT over the whole signal) is NOT causal: a labelled reference for comparison only
(never used in the stream).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

from ecg_phase_ai.config import PhaseConfig


class PhaseError(ValueError):
    """Invalid input or an impossible phase-transformer configuration."""


@dataclass(frozen=True)
class HilbertOutput:
    """In-phase and quadrature components of the outputs ready after one chunk.

    `start` is the absolute index (in input samples from the start of the stream) of the first output sample;
    the arrays hold the components for times start, start + 1, ... (possibly none).
    """

    start: int
    i: np.ndarray  # in-phase: the input at these times
    q: np.ndarray  # quadrature: the Hilbert transform at these times


def design_hilbert(length: int, window: str = "hamming", kaiser_beta: float = 8.0) -> np.ndarray:
    """Coefficients g[0..length-1] of the causal type III FIR; g[j] = windowed 2 / (pi (j - D)) for odd j - D, else 0."""
    if not isinstance(length, (int, np.integer)) or length < 3 or length % 2 == 0:
        raise PhaseError(f"the filter length must be an odd integer >= 3, got {length!r}")
    delay = (length - 1) // 2
    k = np.arange(length) - delay
    ideal = np.zeros(length)
    odd = (k % 2) != 0
    ideal[odd] = 2.0 / (np.pi * k[odd])
    if window == "hamming":
        win = sps.get_window("hamming", length, fftbins=False)
    elif window == "kaiser":
        win = sps.get_window(("kaiser", float(kaiser_beta)), length, fftbins=False)
    else:
        raise PhaseError(f"window must be 'hamming' or 'kaiser', got {window!r}")
    return ideal * win


class CausalHilbert:
    """Streaming Hilbert transformer: `process(chunk)` accepts chunks of any size, including empty ones.

    The input must be finite (use the filtered signal of the preprocessing pipeline; bad samples are handled there).
    """

    def __init__(self, config: PhaseConfig, fs: float) -> None:
        if not (np.isfinite(fs) and fs > 0):
            raise PhaseError(f"sampling rate must be positive, got {fs!r}")
        self.config = config
        self.fs = float(fs)
        self.coefficients = design_hilbert(config.hilbert_length, config.window, config.kaiser_beta)
        self.length = int(config.hilbert_length)
        self.delay = (self.length - 1) // 2  # group delay in samples
        self.reset()

    @property
    def delay_s(self) -> float:
        return self.delay / self.fs

    @property
    def settled_from(self) -> int:
        """Outputs with time below this use history before the start (taken as zeros) and are distorted."""
        return self.delay

    def reset(self) -> None:
        self._history = np.zeros(self.length - 1)  # the last L - 1 inputs; zeros before the start
        self._received = 0  # input samples so far

    def process(self, chunk) -> HilbertOutput:
        x = np.asarray(chunk, dtype=np.float64)
        if x.ndim != 1:
            raise PhaseError(f"a chunk must be one-dimensional, got shape {x.shape}")
        if not np.all(np.isfinite(x)):
            raise PhaseError("the input contains NaN or Inf; give the filtered (finite) signal")
        n = len(x)
        d = self.delay
        extended = np.concatenate([self._history, x])
        q_all = np.convolve(extended, self.coefficients, mode="valid") if n else np.zeros(0)  # one value per input sample
        times = self._received + np.arange(n) - d  # output time of each input sample
        keep = times >= 0
        i_all = extended[d : d + n]  # extended[i + D] = x[n_in + i - D]
        out = HilbertOutput(int(max(self._received - d, 0)) if not keep.any() else int(times[keep][0]), i_all[keep].copy(), q_all[keep].copy())
        self._history = extended[len(extended) - (self.length - 1) :].copy()
        self._received += n
        return out


def analytic_reference(x) -> HilbertOutput:
    """The analytic signal of the whole signal by FFT (scipy). NOT causal: reference only. Aligned with the input (no delay)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2:
        raise PhaseError("the reference needs a one-dimensional signal of at least 2 samples")
    if not np.all(np.isfinite(x)):
        raise PhaseError("the input contains NaN or Inf")
    z = sps.hilbert(x)
    return HilbertOutput(0, z.real.copy(), z.imag.copy())
