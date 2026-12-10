"""Phase features of one cardiac cycle (SRS 7.4; step 4.5, TD-38).

For a cycle [start, end) with the R peak at `r_sample`, from the output of one phase variant (V1 or V2, `CausalPhaseVariant`):

    0 amp_r         A at the R sample / reference amplitude of the variant
    1 amp_max       maximum of A over the valid samples of the cycle / reference amplitude
    2 amp_mean      mean of A over the valid samples of the cycle / reference amplitude
    3 dphi_qrs      unwrapped phase at R + w minus at R - w, radians (w = qrs_half_window_s)
    4 f_qrs         median of the instantaneous frequency in R +- w, Hz
    5 f_spread      robust spread (1.4826 MAD) of the instantaneous frequency over the cycle, Hz
    6 valid_share   share of valid samples (mask of step 4.3) in the cycle

A feature that cannot be computed is NaN and its `defined` flag is False; nothing is invented:
    0-2   defined if the cycle has at least one valid sample
    3     defined if every sample of R +- w is valid
    4, 5  defined if at least `min_frequency_samples` samples have a defined frequency (in R +- w / in the cycle)
    6     always defined for a covered cycle
A cycle that is not completely inside the settled output of the phase chain (the start of a stream, where the first D outputs are
distorted) gives all features NaN and `covered = False`.

Time axis of V2. The band-pass delays the signal (`band_delay_s`, 9 samples = 26 ms for 3-20 Hz at the band centre), so the QRS of V2 stands
`shift` samples later than R: the cycle and the QRS window are shifted by `shift` samples (0 for V1). The shift is one fixed number from the
band, not fitted to the data.

`ready_at` = max(complete_at, end - 1 + shift + D): the decision sample at which the whole cycle is known and its last phase sample exists
(D is the delay of the Hilbert transformer). It is a part of the detection latency.

Streaming: `process(phase_output, cycles)` takes the phase output of a chunk and the cycles completed in the same step; the features of a cycle are
returned as soon as the phase output covers it, in the order of the cycles. The result does not depend on how the stream is cut into chunks.
The unwrapped phase is used only as a difference inside one cycle (it grows without bound over time).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ecg_phase_ai.config import PhaseConfig
from ecg_phase_ai.cycle_analysis import Cycle

from .analytic import PhaseOutput
from .hilbert import PhaseError
from .variants import CausalPhaseVariant

FEATURE_NAMES = ("amp_r", "amp_max", "amp_mean", "dphi_qrs", "f_qrs", "f_spread", "valid_share")
N_FEATURES = len(FEATURE_NAMES)


@dataclass(frozen=True)
class CycleFeatures:
    index: int  # number of the cycle's beat in the stream
    r_sample: int
    rr_prev: int  # samples
    rr_next: int
    complete_at: int
    ready_at: int
    covered: bool  # the cycle lies in the settled output of the phase chain
    values: np.ndarray  # (N_FEATURES,), NaN where not defined
    defined: np.ndarray  # (N_FEATURES,) bool


def cycle_features(out: PhaseOutput, base: int, cycle: Cycle, reference_amplitude: float, half_window: int, min_freq: int, shift: int, min_start: int):
    """Features of one cycle; `out` holds the samples [base, base + len). Returns (values, defined, covered)."""
    values = np.full(N_FEATURES, np.nan)
    defined = np.zeros(N_FEATURES, dtype=bool)
    lo, hi, rc = cycle.start + shift, cycle.end + shift, cycle.r_sample + shift
    if lo < max(base, min_start) or hi > base + len(out.phase) or rc - half_window < lo or rc + half_window >= hi:
        return values, defined, False
    s = slice(lo - base, hi - base)
    valid = out.valid[s]
    amp = out.amplitude[s] / reference_amplitude
    values[6], defined[6] = float(valid.mean()), True
    if valid.any():
        values[0], defined[0] = float(out.amplitude[rc - base] / reference_amplitude), True
        values[1], defined[1] = float(amp[valid].max()), True
        values[2], defined[2] = float(amp[valid].mean()), True
    w = slice(rc - half_window - base, rc + half_window + 1 - base)
    if out.valid[w].all():
        values[3], defined[3] = float(out.unwrapped[rc + half_window - base] - out.unwrapped[rc - half_window - base]), True
    fq = out.frequency_hz[w][out.frequency_valid[w]]
    if len(fq) >= min_freq:
        values[4], defined[4] = float(np.median(fq)), True
    fc = out.frequency_hz[s][out.frequency_valid[s]]
    if len(fc) >= min_freq:
        values[5], defined[5] = float(1.4826 * np.median(np.abs(fc - np.median(fc)))), True
    return values, defined, True


class CycleFeatureExtractor:
    """Streaming features of one variant ("v1" or "v2")."""

    def __init__(self, config: PhaseConfig, fs: float, reference_amplitude: float, variant: str = "v1") -> None:
        if not (np.isfinite(reference_amplitude) and reference_amplitude > 0):
            raise PhaseError(f"reference amplitude must be positive, got {reference_amplitude!r}")
        chain = CausalPhaseVariant(config, fs, reference_amplitude, variant)
        self.variant = variant
        self.reference_amplitude = float(reference_amplitude)
        self.half_window = max(int(round(config.qrs_half_window_s * fs)), 1)
        self.min_freq = config.min_frequency_samples
        self.shift = chain.shift  # the band-pass moves the QRS of V2 later
        self.delay = chain.delay  # Hilbert delay, samples
        self.settled_from = chain.settled_from
        self.reset()

    def reset(self) -> None:
        self._base = 0  # absolute index of the first buffered phase sample
        self._buf: dict[str, np.ndarray] | None = None
        self._pending: list[Cycle] = []
        self._last_end = 0  # end of the last cycle that was given out: the next cycle starts there

    @property
    def pending(self) -> int:
        """Cycles that wait for the phase output."""
        return len(self._pending)

    def process(self, out: PhaseOutput, cycles) -> list[CycleFeatures]:
        if len(out.phase):
            if self._buf is None:
                self._base = out.start
                self._buf = {f: getattr(out, f) for f in _FIELDS}
            else:
                end = self._base + len(self._buf["phase"])
                if out.start != end:
                    raise PhaseError(f"phase output must be contiguous: expected start {end}, got {out.start}")
                self._buf = {f: np.concatenate([self._buf[f], getattr(out, f)]) for f in _FIELDS}
        self._pending.extend(cycles)
        result: list[CycleFeatures] = []
        if self._buf is None:
            return result
        view = PhaseOutput(self._base, **self._buf)
        end = self._base + len(self._buf["phase"])
        while self._pending and self._pending[0].end + self.shift <= end:
            c = self._pending.pop(0)
            self._last_end = c.end
            values, defined, covered = cycle_features(view, self._base, c, self.reference_amplitude, self.half_window, self.min_freq, self.shift, self.settled_from)
            result.append(CycleFeatures(c.index, c.r_sample, c.rr_prev, c.rr_next, c.complete_at, max(c.complete_at, c.end - 1 + self.shift + self.delay), covered, values, defined))
        keep = (self._pending[0].start if self._pending else self._last_end) + self.shift
        if keep > self._base:
            cut = min(keep - self._base, len(self._buf["phase"]))
            self._buf = {f: a[cut:] for f, a in self._buf.items()}
            self._base += cut
        return result


_FIELDS = ("i", "q", "amplitude", "phase", "unwrapped", "frequency_hz", "valid", "frequency_valid")
