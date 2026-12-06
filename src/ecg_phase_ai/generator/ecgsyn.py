"""ECGSYN-style synthetic ECG core (McSharry, Clifford, Tarassenko, Smith, 2003).

Model (three coupled ODEs; the ECG is the z coordinate):

    x' = alpha*x - omega*y
    y' = alpha*y + omega*x
    z' = -sum_i a_i * dtheta_i * exp(-dtheta_i^2 / (2*b_i^2)) - (z - z0)

with alpha = 1 - sqrt(x^2 + y^2), theta = atan2(y, x), dtheta_i = theta - theta_i (wrapped).
One revolution of (x, y) around the unit circle is one heart beat; omega is switched
beat by beat from the RR intervals when theta crosses theta_R (= 0).

Implementation note. Started on the unit circle, (x, y) stays on it and theta grows as the
integral of omega. So theta(t) is built directly (piecewise linear between R-peaks) and only the
z equation is integrated, with an exponential-trapezoid scheme (O(dt^2)). This is the same
system; tests compare it with a plain fourth-order Runge-Kutta integration of all three ODEs.

Morphology parameters are those of Table 1 of the paper, including the heart-rate modulation
alpha_hr = sqrt(mean_hr / 60). Output values are in arbitrary units scaled so that the R peak
of the nominal beat equals `r_amplitude` (about 1 mV); like in the original model, the
amplitude of individual beats then follows from their RR interval (R-peak amplitude modulation).
The diastolic baseline of the nominal beat is shifted to 0.

Synthetic signals are a STYLIZED model, not a recording of a real heart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from scipy.signal import lfilter, lfiltic

WAVES = ("P", "Q", "R", "S", "T")
BASE_A = (1.2, -5.0, 30.0, -7.5, 0.75)  # Table 1, a_i
BASE_B = (0.25, 0.1, 0.1, 0.1, 0.4)  # Table 1, b_i (before the alpha_hr factor)
RR_MIN_S = 0.2
RR_MAX_S = 5.0
_TWO_PI = 2.0 * math.pi


class GeneratorError(ValueError):
    """Invalid generator input."""


def hr_modulation(mean_hr_bpm: float) -> float:
    """Heart-rate dependent factor alpha_hr = sqrt(mean_hr / 60) (Table 1)."""
    if not (math.isfinite(mean_hr_bpm) and mean_hr_bpm > 0):
        raise GeneratorError(f"heart rate must be a positive number, got {mean_hr_bpm!r}")
    return math.sqrt(mean_hr_bpm / 60.0)


def _wrap(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap to [-pi, pi)."""
    return (angle + math.pi) % _TWO_PI - math.pi


@dataclass(frozen=True)
class Morphology:
    """Amplitudes a_i, widths b_i and angles theta_i of the P, Q, R, S, T Gaussian events."""

    a: tuple[float, float, float, float, float]
    b: tuple[float, float, float, float, float]
    theta: tuple[float, float, float, float, float]

    def __post_init__(self) -> None:
        for name in ("a", "b", "theta"):
            values = getattr(self, name)
            if len(values) != 5 or not all(math.isfinite(v) for v in values):
                raise GeneratorError(f"'{name}' must contain 5 finite numbers, got {values!r}")
        if not all(v > 0 for v in self.b):
            raise GeneratorError(f"all widths 'b' must be > 0, got {self.b!r}")

    @classmethod
    def default(
        cls,
        mean_hr_bpm: float = 60.0,
        *,
        p_scale: float = 1.0,
        qrs_scale: float = 1.0,
        t_scale: float = 1.0,
        width_scale: float = 1.0,
    ) -> "Morphology":
        """Normal morphology of the paper for the given mean heart rate."""
        for name, value in (("p_scale", p_scale), ("qrs_scale", qrs_scale), ("t_scale", t_scale)):
            if not (math.isfinite(value) and value >= 0):
                raise GeneratorError(f"'{name}' must be >= 0, got {value!r}")
        if not (math.isfinite(width_scale) and width_scale > 0):
            raise GeneratorError(f"'width_scale' must be > 0, got {width_scale!r}")
        alpha = hr_modulation(mean_hr_bpm)
        scales = (p_scale, qrs_scale, qrs_scale, qrs_scale, t_scale)
        a = tuple(base * scale for base, scale in zip(BASE_A, scales))
        b = tuple(base * alpha * width_scale for base in BASE_B)
        theta = (
            -math.pi / 3.0 * math.sqrt(alpha),
            -math.pi / 12.0 * alpha,
            0.0,
            math.pi / 12.0 * alpha,
            math.pi / 2.0,
        )
        return cls(a=a, b=b, theta=theta)  # type: ignore[arg-type]

    def replace(self, **changes) -> "Morphology":
        return replace(self, **changes)

    def modified(
        self,
        a_mult: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0),
        b_mult: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0),
        theta_mult: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0),
    ) -> "Morphology":
        """Copy with a_i, b_i and theta_i multiplied by the given factors (order P, Q, R, S, T)."""
        if len(a_mult) != 5 or len(b_mult) != 5 or len(theta_mult) != 5:
            raise GeneratorError("a_mult, b_mult and theta_mult must contain 5 numbers (P, Q, R, S, T)")
        return Morphology(
            a=tuple(v * m for v, m in zip(self.a, a_mult)),  # type: ignore[arg-type]
            b=tuple(v * m for v, m in zip(self.b, b_mult)),  # type: ignore[arg-type]
            theta=tuple(v * m for v, m in zip(self.theta, theta_mult)),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class EcgSimulation:
    """Result of a simulation. Times are in seconds from the start of the record."""

    signal: np.ndarray  # arbitrary units: diastolic baseline 0, R of the nominal beat = r_amplitude
    fs: float
    r_times_s: np.ndarray  # exact times of theta = theta_R (ground truth, one per beat)
    r_samples: np.ndarray  # nearest sample of each R time
    beat_bounds_s: np.ndarray  # cycle boundaries (theta = +-pi); beat k = [bounds[k], bounds[k+1])
    rr_s: np.ndarray  # RR plan: rr_s[k] = interval R_k -> R_(k+1)
    scale: float  # factor applied to the raw model output
    mean_hr_bpm: float

    @property
    def time_s(self) -> np.ndarray:
        return np.arange(len(self.signal)) / self.fs

    @property
    def duration_s(self) -> float:
        return len(self.signal) / self.fs

    def crop(self, n_samples: int) -> "EcgSimulation":
        """Keep the first `n_samples`; ground-truth arrays are cut accordingly."""
        n_samples = min(int(n_samples), len(self.signal))
        t_max = n_samples / self.fs
        keep_r = self.r_times_s < t_max
        keep_b = self.beat_bounds_s <= t_max
        return replace(
            self,
            signal=self.signal[:n_samples],
            r_times_s=self.r_times_s[keep_r],
            r_samples=self.r_samples[keep_r],
            beat_bounds_s=self.beat_bounds_s[keep_b],
        )


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _st_window(theta: np.ndarray, th_s: np.ndarray, b_s: np.ndarray, th_t: np.ndarray, b_t: np.ndarray) -> np.ndarray:
    """Smooth 0..1 window over the ST segment: rises after the S wave, falls over the T wave (angle domain)."""
    start0, start1 = th_s + b_s, th_s + 3.0 * b_s
    end0, end1 = th_t - b_t, th_t + b_t
    rise = _smoothstep((theta - start0) / (start1 - start0))
    fall = 1.0 - _smoothstep((theta - end0) / (end1 - end0))
    return rise * fall


def _validate_rr(rr_s: Sequence[float] | np.ndarray) -> np.ndarray:
    rr = np.asarray(rr_s, dtype=float)
    if rr.ndim != 1 or rr.size == 0:
        raise GeneratorError("RR intervals must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(rr)) or rr.min() < RR_MIN_S or rr.max() > RR_MAX_S:
        raise GeneratorError(f"RR intervals must lie within [{RR_MIN_S}, {RR_MAX_S}] s")
    return rr


def _expand_morphology(morphology: Morphology | Sequence[Morphology], n_beats: int) -> list[Morphology]:
    if isinstance(morphology, Morphology):
        return [morphology] * n_beats
    morphs = list(morphology)
    if len(morphs) != n_beats:
        raise GeneratorError(f"need one Morphology per beat: got {len(morphs)} for {n_beats} beats")
    return morphs


def _phase_knots(rr_all: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R-peak times and the piecewise-linear unwrapped phase phi(t) (phi = -pi at t = 0, 2*pi*k at R_k)."""
    r_times = rr_all[0] / 2.0 + np.concatenate(([0.0], np.cumsum(rr_all)))  # R_0 ... R_n
    knot_t = np.concatenate(([0.0], r_times))
    knot_phi = np.concatenate(([-math.pi], _TWO_PI * np.arange(len(r_times))))
    return r_times, knot_t, knot_phi


def _integrate_z(
    t: np.ndarray,
    knot_t: np.ndarray,
    knot_phi: np.ndarray,
    morphs: list[Morphology],
    z_init: float = 0.0,
) -> np.ndarray:
    """Solve z' = f(t) - z on the time grid `t` (uniform step), with f from the Gaussian events."""
    a = np.array([m.a for m in morphs])
    b = np.array([m.b for m in morphs])
    th = np.array([m.theta for m in morphs])

    phi = np.interp(t, knot_t, knot_phi)
    theta = _wrap(phi)
    beat = np.clip(np.floor((phi + math.pi) / _TWO_PI).astype(int), 0, len(morphs) - 1)
    dtheta = _wrap(theta[:, None] - th[beat])
    forcing = -(a[beat] * dtheta * np.exp(-(dtheta**2) / (2.0 * b[beat] ** 2))).sum(axis=1)

    dt = float(t[1] - t[0])
    decay = math.exp(-dt)
    num = [dt / 2.0, dt / 2.0 * decay]
    den = [1.0, -decay]
    zi = lfiltic(num, den, y=[z_init], x=[0.0])
    z, _ = lfilter(num, den, forcing, zi=zi)
    return z


def _reference_levels(morphology: Morphology, mean_rr_s: float, fint: float) -> tuple[float, float]:
    """(R-peak height above the baseline, baseline level) of steady beats at the given mean RR.

    The baseline is the model output at the cycle boundary (theta = +-pi), i.e. in diastole.
    """
    n_beats = int(math.ceil(12.0 / mean_rr_s)) + 4
    rr_all = np.full(n_beats, mean_rr_s)
    r_times, knot_t, knot_phi = _phase_knots(rr_all)
    t = np.arange(int(math.floor(r_times[-2] * fint)) + 1) / fint
    z = _integrate_z(t, knot_t, knot_phi, [morphology] * n_beats)
    heights, baselines = [], []
    for k in range(n_beats - 4, n_beats - 1):
        base = np.interp(r_times[k] - mean_rr_s / 2.0, t, z)
        heights.append(np.interp(r_times[k], t, z) - base)
        baselines.append(base)
    return float(np.median(heights)), float(np.median(baselines))


def simulate_ecg(
    rr_s: Sequence[float] | np.ndarray,
    morphology: Morphology | Sequence[Morphology],
    *,
    fs: float = 360.0,
    internal_factor: int = 4,
    warmup_s: float = 10.0,
    r_amplitude: float = 1.0,
    reference_morphology: Morphology | None = None,
    reference_rr_s: float | None = None,
    st_shift: Sequence[float] | None = None,
) -> EcgSimulation:
    """Simulate `len(rr_s)` heart beats.

    rr_s[k] is the interval R_k -> R_(k+1); the interval before R_0 equals rr_s[0].
    `morphology` is one Morphology for all beats or a list with one per beat.
    The record runs from the cycle boundary before beat 0 to the boundary after the last beat.

    `reference_rr_s` (default: mean of `rr_s`) and `reference_morphology` define the nominal beat that
    gets the amplitude `r_amplitude`. `st_shift` is an optional per-beat displacement of the ST segment,
    added to the signal in output units (smooth window between the S and T waves).
    """
    if not (math.isfinite(fs) and fs > 0):
        raise GeneratorError(f"fs must be > 0, got {fs!r}")
    if int(internal_factor) != internal_factor or internal_factor < 1:
        raise GeneratorError(f"internal_factor must be an integer >= 1, got {internal_factor!r}")
    if not (math.isfinite(warmup_s) and warmup_s >= 0):
        raise GeneratorError(f"warmup_s must be >= 0, got {warmup_s!r}")
    if not (math.isfinite(r_amplitude) and r_amplitude > 0):
        raise GeneratorError(f"r_amplitude must be > 0, got {r_amplitude!r}")

    rr = _validate_rr(rr_s)
    n = len(rr)
    morphs = _expand_morphology(morphology, n)
    ref = reference_morphology if reference_morphology is not None else morphs[0]

    w = int(math.ceil(warmup_s / rr[0])) if warmup_s > 0 else 0
    rr_all = np.concatenate((np.full(w, rr[0]), rr))
    morphs_all = [morphs[0]] * w + morphs
    r_times, knot_t, knot_phi = _phase_knots(rr_all)

    t_b = r_times[w] - rr[0] / 2.0 if w >= 1 else 0.0  # cycle boundary before the first real beat
    t_end = r_times[w + n - 1] + rr[n - 1] / 2.0  # boundary after the last beat

    fint = fs * internal_factor
    n_out = int(math.floor((t_end - t_b) * fs + 1e-9))
    j0 = int(math.floor(t_b * fint + 1e-9))
    t0 = t_b - j0 / fint
    t = t0 + np.arange(j0 + n_out * internal_factor) / fint

    z = _integrate_z(t, knot_t, knot_phi, morphs_all)
    mean_rr = float(rr.mean())
    ref_rr = mean_rr if reference_rr_s is None else float(reference_rr_s)
    if not (RR_MIN_S <= ref_rr <= RR_MAX_S):
        raise GeneratorError(f"reference RR must lie within [{RR_MIN_S}, {RR_MAX_S}] s, got {ref_rr!r}")
    height, baseline = _reference_levels(ref, ref_rr, fint)
    scale = r_amplitude / height
    signal = scale * (z[j0::internal_factor][:n_out] - baseline)

    if st_shift is not None:
        shift = np.asarray(st_shift, dtype=float)
        if shift.shape != (n,) or not np.all(np.isfinite(shift)):
            raise GeneratorError(f"st_shift must contain one finite number per beat ({n})")
        if np.any(shift != 0.0):
            shift_all = np.concatenate((np.zeros(w), shift))
            phi = np.interp(t_b + np.arange(n_out) / fs, knot_t, knot_phi)
            beat = np.clip(np.floor((phi + math.pi) / _TWO_PI).astype(int), 0, len(morphs_all) - 1)
            th_s = np.array([m.theta[3] for m in morphs_all])[beat]
            b_s = np.array([m.b[3] for m in morphs_all])[beat]
            th_t = np.array([m.theta[4] for m in morphs_all])[beat]
            b_t = np.array([m.b[4] for m in morphs_all])[beat]
            signal = signal + shift_all[beat] * _st_window(_wrap(phi), th_s, b_s, th_t, b_t)

    r_rel = r_times[w : w + n] - t_b
    bounds = np.empty(n + 1)
    bounds[0] = 0.0
    bounds[1:] = r_times[w + 1 : w + n + 1] - rr / 2.0 - t_b
    return EcgSimulation(
        signal=signal,
        fs=float(fs),
        r_times_s=r_rel,
        r_samples=np.rint(r_rel * fs).astype(int),
        beat_bounds_s=bounds,
        rr_s=rr,
        scale=float(scale),
        mean_hr_bpm=60.0 / mean_rr,
    )
