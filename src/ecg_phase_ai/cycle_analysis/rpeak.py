"""Streaming R-peak detector in the spirit of Pan and Tompkins (SRS 8.2, TD-15, TD-27).

The detector sees only the past. A peak of the energy curve can be recognised as a peak only after the curve
starts to fall, so every beat is reported with a delay (`RPeak.detected_at` is the sample at which the decision
was made; the latency of a beat is `detected_at - sample`). Beats found while the thresholds are being learned
(first `learning_s` seconds) are reported at the end of the learning time.

Steps: band-pass (QRS energy) -> five-point derivative -> squaring -> moving-window integration (MWI) ->
local maxima of the MWI are candidates -> adaptive thresholds between a signal-peak and a noise-peak estimate ->
refractory period, T-wave check by slope, search-back for a missed beat.

The exact R position is the extreme of the buffered input (relative to its local median) in a window before the MWI
peak. Its polarity (upward or downward R) is the majority of the last beats; the very first beats use the largest
absolute deviation. Following the polarity keeps a deep wave of the opposite sign (for example an inverted T wave
after a wide premature beat) from being taken for R.

Candidates are decided in order, one by one, and all positions are absolute sample indices, so the result does not
depend on how the input is cut into chunks. Input must be finite (see `preprocessing.CausalFilter`, field `raw`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

from ecg_phase_ai.config import RPeakConfig
from ecg_phase_ai.preprocessing import PreprocessingError


@dataclass(frozen=True)
class RPeak:
    """One detected beat."""

    sample: int  # absolute index of the R peak (largest deviation in the QRS region)
    detected_at: int  # absolute index of the sample at which the detector could decide
    mwi_value: float  # height of the energy curve at the decision peak


class RPeakDetector:
    """Streaming detector: `process(chunk)` returns the beats decided while this chunk was processed."""

    def __init__(self, config: RPeakConfig, fs: float) -> None:
        if not (np.isfinite(fs) and fs > 0):
            raise PreprocessingError(f"sampling rate must be positive, got {fs!r}")
        if config.band_high_hz >= fs / 2.0:
            raise PreprocessingError(f"band_high_hz = {config.band_high_hz} Hz must stay below the Nyquist frequency {fs / 2.0} Hz")
        self.config = config
        self.fs = float(fs)
        self._sos = sps.butter(config.band_order, [config.band_low_hz, config.band_high_hz], btype="bandpass", output="sos", fs=fs)
        self._w = max(int(round(config.integration_window_s * fs)), 2)
        self._refractory = max(int(round(config.refractory_s * fs)), 1)
        self._t_window = int(round(config.t_wave_window_s * fs))
        self._learning = int(round(config.learning_s * fs))
        self._keep = int(round(config.buffer_s * fs))
        self._loc_window = max(int(round(config.localization_window_s * fs)), 2)
        self._refine = max(int(round(config.refine_window_s * fs)), 1)
        self._smooth = max(int(round(config.energy_smooth_s * fs)), 1)
        self._confirm = int(round(config.confirm_window_s * fs))
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self._total = 0  # samples seen
        self._zi: np.ndarray | None = None
        self._band_tail = np.zeros(4)  # last four band-passed samples (for the derivative)
        self._sq_tail = np.zeros(self._w - 1)  # last squared derivative samples (for the integrator)
        self._m_tail = np.zeros(2)  # last two MWI samples (for local maxima)
        self._base = 0  # absolute index of the first buffered sample
        self._raw = np.empty(0)
        self._d = np.empty(0)  # |derivative|
        self._learned = False
        self._learning_candidates: list[tuple[int, float]] = []
        self._spki = 0.0  # signal-peak estimate (height of the energy curve at beats)
        self._npki = 0.0  # noise-peak estimate
        self._last_beat_p = None  # MWI peak position of the last beat
        self._last_loc: int | None = None  # R position of the last beat
        self._last_slope = 0.0
        self._rr: list[int] = []
        self._votes: list[int] = []  # polarity votes of the last beats
        self._polarity = 0  # +1 upward R, -1 downward R, 0 not known yet
        self._pending: list[tuple[int, float]] = []  # noise candidates since the last beat (for search-back)
        self._hold: tuple[int, float] | None = None  # strongest candidate of the confirmation window (position, height)
        self._hold_anchor = 0  # position of the first candidate of the window

    # ------------------------------------------------------------------ public
    def process(self, chunk) -> list[RPeak]:
        x = np.asarray(chunk, dtype=np.float64)
        if x.ndim != 1:
            raise PreprocessingError(f"a chunk must be one-dimensional, got shape {x.shape}")
        if len(x) == 0:
            return []
        if not np.all(np.isfinite(x)):
            raise PreprocessingError("the chunk must be finite: pass the held values from CausalFilter (FilterOutput.raw)")

        if self._zi is None:
            self._zi = sps.sosfilt_zi(self._sos) * x[0]
        band, self._zi = sps.sosfilt(self._sos, x, zi=self._zi)

        ext = np.concatenate((self._band_tail, band))
        derivative = (2.0 * ext[4:] + ext[3:-1] - ext[1:-3] - 2.0 * ext[:-4]) * (self.fs / 8.0)
        self._band_tail = ext[-4:]

        squared = derivative**2
        sq_ext = np.concatenate((self._sq_tail, squared))
        mwi = np.convolve(sq_ext, np.full(self._w, 1.0 / self._w), mode="valid")
        self._sq_tail = sq_ext[len(sq_ext) - (self._w - 1) :] if self._w > 1 else np.empty(0)

        before = self._total
        self._raw = np.concatenate((self._raw, x))
        self._d = np.concatenate((self._d, np.abs(derivative)))
        self._total += len(x)

        m_ext = np.concatenate((self._m_tail, mwi))
        self._m_tail = m_ext[-2:]
        inner = m_ext[1:-1]
        is_peak = (m_ext[:-2] < inner) & (inner >= m_ext[2:]) & (inner > 0.0)
        beats: list[RPeak] = []
        for j in np.flatnonzero(is_peak):
            p = before - 1 + int(j)  # absolute index of the candidate; m_ext[1] is sample before - 1
            if p < 0:
                continue
            detected_at = p + 1
            if not self._learned and detected_at > self._learning:
                self._finish_learning(beats)
            if not self._learned:
                self._learning_candidates.append((p, float(inner[j])))
            else:
                self._on_candidate(p, float(inner[j]), detected_at, beats)
        if not self._learned and self._total > self._learning:
            self._finish_learning(beats)
        if self._hold is not None and self._total >= self._hold_anchor + self._confirm + 2:
            self._flush_hold(beats)  # no later candidate can fall into the window any more

        overflow = len(self._raw) - self._keep
        if overflow > 0:
            self._raw, self._d = self._raw[overflow:], self._d[overflow:]
            self._base += overflow
        return beats

    # ------------------------------------------------------------------ internals
    def _slice(self, buffer: np.ndarray, start: int, stop: int) -> np.ndarray:
        start = max(start, self._base)
        stop = min(stop, self._base + len(buffer))
        return buffer[start - self._base : stop - self._base] if stop > start else buffer[:0]

    def _slope(self, p: int) -> float:
        window = self._slice(self._d, p - self._w, p + 1)
        return float(window.max()) if len(window) else 0.0

    def _locate(self, p: int) -> tuple[int, int] | None:
        """(position of R, polarity vote) or None. The vote is the sign of the largest absolute deviation."""
        start = p - self._loc_window
        if self._last_loc is not None:
            start = max(start, self._last_loc + 1)
        start = max(start, self._base)
        segment = self._slice(self._raw, start, p + 1)
        if len(segment) == 0:
            return None
        deviation = segment - np.median(segment)
        largest = int(np.argmax(np.abs(deviation)))
        vote = 1 if deviation[largest] >= 0 else -1
        if self.config.localization == "energy":
            return start + self._energy_index(start, p, deviation), vote
        index = largest if not self._polarity else int(np.argmax(self._polarity * deviation))
        return start + index, vote

    def _energy_index(self, start: int, p: int, deviation: np.ndarray) -> int:
        """Centre of the steepest slope (polarity does not matter), then the largest |deviation| close to it."""
        energy = self._slice(self._d, start, p + 1) ** 2
        k = min(self._smooth, len(energy))
        smooth = np.convolve(energy, np.full(k, 1.0 / k), mode="same")[: len(deviation)]
        centre = int(np.argmax(smooth))
        lo, hi = max(centre - self._refine, 0), min(centre + self._refine, len(deviation) - 1) + 1
        return lo + int(np.argmax(np.abs(deviation[lo:hi])))

    def _accept(self, p: int, v: float, detected_at: int, weight: float, beats: list[RPeak]) -> bool:
        located = self._locate(p)
        if located is None:
            return False
        loc, vote = located
        if self._last_loc is not None and loc - self._last_loc < self._refractory:
            return False
        self._votes = (self._votes + [vote])[-self.config.rr_history :]
        self._polarity = 1 if sum(self._votes) >= 0 else -1
        self._spki = weight * v + (1.0 - weight) * self._spki
        if self._last_loc is not None:
            self._rr.append(loc - self._last_loc)
            self._rr = self._rr[-self.config.rr_history :]
        self._last_loc = loc
        self._last_beat_p = p
        self._last_slope = self._slope(p)
        self._pending = []
        beats.append(RPeak(loc, detected_at, v))
        return True

    def _finish_learning(self, beats: list[RPeak]) -> None:
        self._learned = True
        candidates = self._learning_candidates
        self._learning_candidates = []
        if not candidates:
            return
        top = max(v for _, v in candidates)
        chosen: list[tuple[int, float]] = []
        for p, v in sorted(candidates, key=lambda c: -c[1]):
            if v >= 0.5 * top and all(abs(p - q) >= self._refractory for q, _ in chosen):
                chosen.append((p, v))
        chosen.sort()
        others = [v for p, v in candidates if (p, v) not in chosen]
        self._spki = float(np.mean([v for _, v in chosen]))
        self._npki = float(np.mean(others)) if others else 0.1 * self._spki
        spki = self._spki
        for p, v in chosen:
            self._accept(p, v, self._learning, 0.0, beats)
        self._spki = spki

    def _threshold(self) -> float:
        return self._npki + self.config.threshold_factor * (self._spki - self._npki)

    def _note_noise(self, p: int, v: float) -> None:
        self._npki = 0.125 * v + 0.875 * self._npki
        self._pending.append((p, v))

    def _flush_hold(self, beats: list[RPeak]) -> None:
        """Decide the beat of the confirmation window. The decision time is fixed by the window, not by the chunking."""
        p, v = self._hold
        self._hold = None
        if not self._accept(p, v, self._hold_anchor + self._confirm + 2, 0.125, beats):
            self._note_noise(p, v)

    def _on_candidate(self, p: int, v: float, detected_at: int, beats: list[RPeak]) -> None:
        cfg = self.config
        if self._hold is not None:
            if p <= self._hold_anchor + self._confirm:  # inside the window: the stronger candidate wins
                if v > self._hold[1]:
                    self._note_noise(*self._hold)  # the weaker one (for example a P wave) counts as noise
                    self._hold = (p, v)
                else:
                    self._note_noise(p, v)
                return
            self._flush_hold(beats)
        # search-back: no beat for too long -> take the best earlier candidate above half the threshold
        if self._last_beat_p is not None and len(self._rr) >= 2 and self._pending:
            average = float(np.mean(self._rr))
            if p - self._last_beat_p > cfg.searchback_factor * average:
                half = 0.5 * self._threshold()
                options = [c for c in self._pending if c[1] > half and c[0] - self._last_beat_p >= self._refractory]
                if options:
                    best = max(options, key=lambda c: c[1])
                    self._accept(best[0], best[1], detected_at, 0.25, beats)
                    self._pending = [c for c in self._pending if c[0] > best[0]]

        since = p - self._last_beat_p if self._last_beat_p is not None else None
        if since is not None and since < self._refractory:
            return  # too close to the last beat: ignored
        is_t_wave = since is not None and since < self._t_window and self._slope(p) < cfg.t_slope_ratio * self._last_slope
        if v > self._threshold() and not is_t_wave:
            if self._confirm == 0:
                if self._accept(p, v, detected_at, 0.125, beats):
                    return
            else:
                self._hold, self._hold_anchor = (p, v), p
                return
        self._note_noise(p, v)
