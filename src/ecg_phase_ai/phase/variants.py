"""Variants of the phase representation for the comparison in Exp. 3 (SRS 17; step 4.4).

    V1  wide band     the analytic signal of the whole filtered ECG (0.5-40 Hz): `CausalPhase` (step 4.3).
    V2  narrow band   a causal band-pass (`narrow_low_hz`..`narrow_high_hz`, default 3-20 Hz, chosen on train and val in step 4.4, TD-37) in front of the same
                      Hilbert transformer. P and T almost disappear, the phase of the QRS becomes better defined.
                      The band-pass adds its own delay (it depends on the frequency; `band_delay_s` is its value at the centre).
    V3  cycle phase   the linear phase 0..2 pi between two neighbouring R peaks (`CyclePhaseBuilder`). The phase of the sample n
                      between R[k] and R[k+1] is 2 pi (n - R[k]) / (R[k+1] - R[k]). It exists only after R[k+1] has been decided.

Each variant has its own amplitude scale: the amplitude of the band-passed signal is not the R height of the wide-band signal, so the
mask of V1 and V2 uses `phase_reference_amplitude` (the median amplitude of the analytic signal at the R peaks of the reference
segment, computed with the same chain). Nothing is invented: before the first R and after the last R of a stream V3 has no value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.signal as sps

from ecg_phase_ai.config import PhaseConfig

from .analytic import CausalPhase, PhaseOutput
from .hilbert import PhaseError

VARIANTS = ("v1", "v2")


class NarrowBand:
    """Causal band-pass with state between chunks (second-order sections). It starts at rest (zero state): the input is
    already high-passed, so its mean is about zero."""

    def __init__(self, config: PhaseConfig, fs: float) -> None:
        if not (np.isfinite(fs) and fs > 0):
            raise PhaseError(f"sampling rate must be positive, got {fs!r}")
        if config.narrow_high_hz >= fs / 2.0:
            raise PhaseError(f"narrow_high_hz = {config.narrow_high_hz} Hz must stay below the Nyquist frequency {fs / 2.0} Hz")
        self.fs = float(fs)
        self.sos = sps.butter(config.narrow_order, [config.narrow_low_hz, config.narrow_high_hz], btype="bandpass", output="sos", fs=fs)
        centre = float(np.sqrt(config.narrow_low_hz * config.narrow_high_hz))
        w, gd = sps.group_delay(sps.sos2tf(self.sos), w=[centre], fs=fs)
        self.band_delay_s = float(gd[0] / fs)  # group delay at the centre of the band, seconds
        self.reset()

    def reset(self) -> None:
        self._zi = np.zeros((self.sos.shape[0], 2))

    def process(self, chunk) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float64).ravel()
        if not np.all(np.isfinite(x)):
            raise PhaseError("the input of the narrow-band filter must be finite")
        if len(x) == 0:
            return x
        y, self._zi = sps.sosfilt(self.sos, x, zi=self._zi)
        return y


class CausalPhaseVariant:
    """Streaming V1 or V2: `process(chunk)` returns `PhaseOutput` (see `CausalPhase`)."""

    def __init__(self, config: PhaseConfig, fs: float, reference_amplitude: float, variant: str = "v1") -> None:
        if variant not in VARIANTS:
            raise PhaseError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self._band = NarrowBand(config, fs) if variant == "v2" else None
        self._phase = CausalPhase(config, fs, reference_amplitude)
        self.delay = self._phase.delay  # Hilbert delay, samples
        self.band_delay_s = self._band.band_delay_s if self._band is not None else 0.0
        self.shift = int(round(self.band_delay_s * fs))  # the band-pass puts the QRS of V2 this many samples later than R (0 for V1)
        self.settled_from = self._phase.settled_from

    def reset(self) -> None:
        if self._band is not None:
            self._band.reset()
        self._phase.reset()

    def process(self, chunk) -> PhaseOutput:
        x = np.asarray(chunk, dtype=np.float64).ravel()
        if self._band is not None:
            x = self._band.process(x)
        return self._phase.process(x)


def phase_reference_amplitude(config: PhaseConfig, fs: float, filtered_reference, r_samples, variant: str = "v1") -> float:
    """Median amplitude of the analytic signal of the variant at the QRS of a FILTERED reference segment: at R + `shift`
    (the band-pass of V2 moves the QRS later, see `CausalPhaseVariant.shift`; 0 for V1)."""
    x = np.asarray(filtered_reference, dtype=np.float64)
    chain = CausalPhaseVariant(config, fs, 1.0, variant)
    out = chain.process(x)
    amp = out.amplitude
    first = max(chain.settled_from, int(round(0.5 * fs)))
    r = np.asarray(r_samples, dtype=int) + chain.shift
    r = r[(r >= first) & (r < len(amp))]
    if len(r) < 3:
        raise PhaseError(f"the reference segment gives {len(r)} usable R peaks, at least 3 are needed")
    value = float(np.median(amp[r]))
    if not np.isfinite(value) or value <= 0:
        raise PhaseError("the reference amplitude of the variant is not positive")
    return value


@dataclass(frozen=True)
class CycleSegment:
    """Phase of the cardiac cycle between two neighbouring R peaks: samples [start, end), phase 2 pi (n - start) / (end - start)."""

    start: int  # R[k]
    end: int  # R[k+1]
    phase: np.ndarray  # in [0, 2 pi)
    known_at: int  # decision sample of R[k+1]: the segment is known from here on


class CyclePhaseBuilder:
    """Streaming V3: `process(beats)` takes the beats decided in one step and returns the finished segments."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._prev = None

    def process(self, beats) -> list[CycleSegment]:
        out: list[CycleSegment] = []
        for beat in beats:
            if self._prev is not None:
                if beat.sample <= self._prev.sample:
                    raise PhaseError(f"beats must come in increasing order of position: {beat.sample} after {self._prev.sample}")
                n = beat.sample - self._prev.sample
                out.append(CycleSegment(self._prev.sample, beat.sample, 2.0 * np.pi * np.arange(n) / n, beat.detected_at))
            self._prev = beat
        return out
