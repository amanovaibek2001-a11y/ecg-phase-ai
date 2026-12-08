"""Causal filters with state kept between chunks (SRS 6.1, 6.3; TD-05, TD-24).

Cascade: high-pass (baseline wander) -> notch (mains) -> low-pass (high-frequency noise), second-order
sections (`scipy.signal.sosfilt`). Everything looks only at the past: the output at time t does not depend on
samples after t, and the result does not depend on how the signal is cut into chunks.

IIR filters have a group delay that depends on frequency; `frequency_response` measures it. The zero-phase
`offline_reference` (filtfilt) is NOT causal: it is a labelled reference for comparison and is never used
in the stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

from ecg_phase_ai.config import PreprocessingConfig


class PreprocessingError(ValueError):
    """Invalid input or an impossible filter configuration."""


@dataclass(frozen=True)
class FilterOutput:
    """Result of one chunk: filtered signal and a mask of input samples that were not finite numbers."""

    signal: np.ndarray  # float64, same length as the input chunk
    bad: np.ndarray  # bool, True where the input was NaN/Inf (the value was held from the past)
    raw: np.ndarray  # float64, the input with bad samples replaced by the held value (for the quality check)


def design_sos(config: PreprocessingConfig, fs: float) -> np.ndarray:
    """Second-order sections of the whole cascade for sampling rate `fs`."""
    nyquist = fs / 2.0
    if not (np.isfinite(fs) and fs > 0):
        raise PreprocessingError(f"sampling rate must be positive, got {fs!r}")
    if config.lowpass_hz >= nyquist:
        raise PreprocessingError(f"lowpass_hz = {config.lowpass_hz} Hz must stay below the Nyquist frequency {nyquist} Hz")
    if config.highpass_hz >= nyquist:
        raise PreprocessingError(f"highpass_hz = {config.highpass_hz} Hz must stay below the Nyquist frequency {nyquist} Hz")
    parts = [sps.butter(config.highpass_order, config.highpass_hz, btype="highpass", output="sos", fs=fs)]
    if config.notch_enabled:
        if config.notch_hz >= nyquist:
            raise PreprocessingError(f"notch_hz = {config.notch_hz} Hz must stay below the Nyquist frequency {nyquist} Hz")
        b, a = sps.iirnotch(config.notch_hz, config.notch_q, fs=fs)
        parts.append(sps.tf2sos(b, a))
    parts.append(sps.butter(config.lowpass_order, config.lowpass_hz, btype="lowpass", output="sos", fs=fs))
    return np.vstack(parts)


class CausalFilter:
    """Streaming filter: `process(chunk)` can be called with chunks of any size, including empty ones.

    Non-finite input values (NaN/Inf) are replaced by the last finite value *from the past* and reported in
    `FilterOutput.bad`; samples before the first finite value are output as 0 and reported as bad. The filter
    state starts at the steady state of the first finite sample, so a signal that begins away from zero does
    not produce a start-up step.
    """

    def __init__(self, config: PreprocessingConfig, fs: float) -> None:
        self.config = config
        self.fs = float(fs)
        self.sos = design_sos(config, self.fs)
        self.reset()

    def reset(self) -> None:
        self._zi: np.ndarray | None = None
        self._hold: float | None = None

    def process(self, chunk) -> FilterOutput:
        x = np.asarray(chunk, dtype=np.float64)
        if x.ndim != 1:
            raise PreprocessingError(f"a chunk must be one-dimensional, got shape {x.shape}")
        n = len(x)
        out = np.zeros(n)
        raw = np.zeros(n)
        bad = ~np.isfinite(x)
        if n == 0:
            return FilterOutput(out, bad, raw)

        start = 0
        if self._hold is None:
            finite = np.flatnonzero(~bad)
            if finite.size == 0:
                return FilterOutput(out, bad, raw)  # nothing valid yet: zeros, all flagged
            start = int(finite[0])
            self._hold = float(x[start])
            self._zi = sps.sosfilt_zi(self.sos) * self._hold

        segment = x[start:]
        segment_bad = bad[start:]
        padded = np.concatenate(([self._hold], segment))
        index = np.where(np.concatenate(([False], segment_bad)), 0, np.arange(len(padded)))
        np.maximum.accumulate(index, out=index)
        filled = padded[index][1:]
        self._hold = float(filled[-1])

        filtered, self._zi = sps.sosfilt(self.sos, filled, zi=self._zi)
        out[start:] = filtered
        raw[start:] = filled
        return FilterOutput(out, bad, raw)


def frequency_response(config: PreprocessingConfig, fs: float, freqs_hz) -> tuple[np.ndarray, np.ndarray]:
    """Gain (linear) and group delay (seconds) of the cascade at the given frequencies."""
    sos = design_sos(config, fs)
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    if freqs.ndim != 1 or freqs.size < 2 or np.any(freqs <= 0) or np.any(freqs >= fs / 2.0):
        raise PreprocessingError("freqs_hz must be a 1-D array of at least 2 values inside (0, fs/2)")
    _, h = sps.sosfreqz(sos, worN=freqs, fs=fs)
    gain = np.abs(h)
    # group delay = -d(phase)/d(omega), by a central difference on a finely spaced grid around each frequency
    step = 1e-3
    lo = np.maximum(freqs * (1 - step), 1e-6)
    hi = np.minimum(freqs * (1 + step), fs / 2.0 * (1 - 1e-9))
    _, h_lo = sps.sosfreqz(sos, worN=lo, fs=fs)
    _, h_hi = sps.sosfreqz(sos, worN=hi, fs=fs)
    dphi = np.unwrap(np.stack([np.angle(h_lo), np.angle(h_hi)]), axis=0)
    delay = -(dphi[1] - dphi[0]) / (2.0 * np.pi * (hi - lo))
    return gain, delay


def offline_reference(x, config: PreprocessingConfig, fs: float) -> np.ndarray:
    """Zero-phase filtering of a whole record (filtfilt). NOT causal: a reference for comparison only."""
    sos = design_sos(config, fs)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) < 3 * (2 * len(sos) + 1) + 1:
        raise PreprocessingError("the signal is too short for the offline reference filter")
    return sps.sosfiltfilt(sos, x)
