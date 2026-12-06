"""RR-interval series with a realistic spectrum (step 2.2; McSharry et al., 2003, eq. 1).

The RR tachogram T(t) has a bimodal power spectrum, the sum of two Gaussians:

    S(f) = s1^2 / sqrt(2*pi*c1^2) * exp(-(f - f1)^2 / (2*c1^2))     LF, Mayer waves  (f1 = 0.1 Hz)
         + s2^2 / sqrt(2*pi*c2^2) * exp(-(f - f2)^2 / (2*c2^2))     HF, respiration  (f2 = 0.25 Hz)

with s1^2 / s2^2 = LF/HF ratio. A series with this spectrum is made by an inverse FFT of
sqrt(S(f)) with random phases, then scaled to the requested mean and standard deviation.
The standard deviation of RR follows from the heart-rate one as std_rr = 60 * hr_std / hr^2
(first-order error propagation; the same formula as in the original ECGSYN software).

Beats are then taken along the series: t_(n+1) = t_n + T(t_n).
"""

from __future__ import annotations

import math

import numpy as np

from .ecgsyn import RR_MAX_S, RR_MIN_S, GeneratorError

_FS_RR = 8.0  # sampling rate of the internal tachogram, Hz (spectrum content is below 1 Hz)


def rr_spectrum(
    f: np.ndarray,
    *,
    lf_hz: float = 0.1,
    hf_hz: float = 0.25,
    lf_sigma_hz: float = 0.1,
    hf_sigma_hz: float = 0.1,
    lf_hf_ratio: float = 0.5,
) -> np.ndarray:
    """Power spectrum S(f) of the RR tachogram (arbitrary overall scale)."""
    p_lf = lf_hf_ratio / (1.0 + lf_hf_ratio)
    p_hf = 1.0 / (1.0 + lf_hf_ratio)
    lf = p_lf / math.sqrt(2.0 * math.pi * lf_sigma_hz**2) * np.exp(-((f - lf_hz) ** 2) / (2.0 * lf_sigma_hz**2))
    hf = p_hf / math.sqrt(2.0 * math.pi * hf_sigma_hz**2) * np.exp(-((f - hf_hz) ** 2) / (2.0 * hf_sigma_hz**2))
    return lf + hf


def rr_series(
    rng: np.random.Generator,
    n_samples: int,
    fs_rr: float,
    mean_rr_s: float,
    std_rr_s: float,
    **spectrum,
) -> np.ndarray:
    """Tachogram T(t) sampled at `fs_rr` with the bimodal spectrum, mean `mean_rr_s`, std `std_rr_s`."""
    if std_rr_s == 0.0:
        return np.full(n_samples, mean_rr_s)
    n = int(n_samples)
    f = np.fft.rfftfreq(n, d=1.0 / fs_rr)
    amplitude = np.sqrt(rr_spectrum(f, **spectrum))
    phase = rng.uniform(0.0, 2.0 * math.pi, size=f.shape)
    coefficients = amplitude * np.exp(1j * phase)
    coefficients[0] = 0.0  # no DC: the mean is set explicitly
    x = np.fft.irfft(coefficients, n=n)
    x = (x - x.mean()) / x.std()
    return mean_rr_s + std_rr_s * x


def rr_plan(
    seed: int,
    duration_s: float,
    mean_hr_bpm: float,
    hr_std_bpm: float,
    **spectrum,
) -> np.ndarray:
    """Beat-by-beat RR intervals (seconds) that cover at least `duration_s`; deterministic in `seed`."""
    if not (math.isfinite(duration_s) and duration_s > 0):
        raise GeneratorError(f"duration must be > 0, got {duration_s!r}")
    if not (math.isfinite(mean_hr_bpm) and mean_hr_bpm > 0):
        raise GeneratorError(f"heart rate must be > 0, got {mean_hr_bpm!r}")
    if not (math.isfinite(hr_std_bpm) and hr_std_bpm >= 0):
        raise GeneratorError(f"heart-rate standard deviation must be >= 0, got {hr_std_bpm!r}")

    mean_rr = 60.0 / mean_hr_bpm
    std_rr = 60.0 * hr_std_bpm / mean_hr_bpm**2

    total_s = duration_s * 1.3 + 60.0 + 10.0 * mean_rr
    n_samples = 1 << int(math.ceil(math.log2(total_s * _FS_RR)))
    series = rr_series(np.random.default_rng(seed), n_samples, _FS_RR, mean_rr, std_rr, **spectrum)
    grid = np.arange(n_samples) / _FS_RR

    rr: list[float] = []
    t = 0.0
    while t < duration_s + mean_rr:
        value = float(np.interp(t, grid, series))
        if not (RR_MIN_S <= value <= RR_MAX_S):  # also stops runaway loops for absurd settings
            raise GeneratorError(
                f"RR variability is too large for this heart rate: got RR = {value:.2f} s, "
                f"allowed range is [{RR_MIN_S}, {RR_MAX_S}] s; reduce hr_std_bpm"
            )
        rr.append(value)
        t += value
    return np.asarray(rr)


def rr_summary(rr_s: np.ndarray) -> dict[str, float]:
    """Mean heart rate, SDNN and RMSSD of an RR sequence (as realised, not as requested)."""
    rr = np.asarray(rr_s, dtype=float)
    if rr.size < 3:
        raise GeneratorError("need at least 3 RR intervals")
    return {
        "mean_hr_bpm": 60.0 / float(rr.mean()),
        "sdnn_ms": float(rr.std(ddof=1) * 1000.0),
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000.0),
    }
