"""Amplitude normalization: robust centre and scale (SRS 6.1, METHODOLOGY section 4).

centre = median, scale = 1.4826 * MAD (MAD = median absolute deviation; the factor makes the scale equal to the
standard deviation for Gaussian noise). Two modes:

* frozen  - centre and scale are fixed from a reference segment (a calibration profile). An amplitude anomaly
            stays visible, because the scale does not follow it. Default.
* rolling - centre and scale follow the last `window` seconds and are refreshed every `hop` seconds at fixed
            sample positions, so the result does not depend on the chunk size. It can adapt to (and hide)
            amplitude changes; it is kept as an option for comparison, as the methodology requires.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .filters import PreprocessingError

MAD_TO_STD = 1.4826
_MIN_SCALE = 1e-9


def robust_center_scale(x) -> tuple[float, float]:
    """(median, 1.4826 * MAD) of the finite samples of `x`."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 2:
        raise PreprocessingError("at least 2 finite samples are needed to estimate the scale")
    center = float(np.median(x))
    scale = float(MAD_TO_STD * np.median(np.abs(x - center)))
    return center, scale


@dataclass(frozen=True)
class FrozenNormalizer:
    """(x - center) / scale with a fixed centre and scale."""

    center: float
    scale: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.center) and np.isfinite(self.scale)) or self.scale <= _MIN_SCALE:
            raise PreprocessingError(f"invalid normalizer: center={self.center!r}, scale={self.scale!r} (scale must be > 0)")

    @classmethod
    def from_reference(cls, reference) -> "FrozenNormalizer":
        """Fix centre and scale from a reference segment (for example the first normal seconds of a record)."""
        center, scale = robust_center_scale(reference)
        if scale <= _MIN_SCALE:
            raise PreprocessingError("the reference segment is flat: the scale cannot be estimated")
        return cls(center, scale)

    def apply(self, x) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.center) / self.scale


class RollingNormalizer:
    """Streaming robust normalization over a sliding window. Output is NaN until the first refresh (one hop)."""

    def __init__(self, fs: float, window_s: float, hop_s: float) -> None:
        if not (np.isfinite(fs) and fs > 0):
            raise PreprocessingError(f"sampling rate must be positive, got {fs!r}")
        self.window = int(round(window_s * fs))
        self.hop = int(round(hop_s * fs))
        if self.hop < 2 or self.window < self.hop:
            raise PreprocessingError("rolling window and hop are too short for this sampling rate")
        self.reset()

    def reset(self) -> None:
        self._buffer = np.empty(0)
        self._count = 0
        self._center: float | None = None
        self._scale: float | None = None

    @property
    def ready(self) -> bool:
        return self._center is not None

    def process(self, chunk) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float64)
        if x.ndim != 1:
            raise PreprocessingError(f"a chunk must be one-dimensional, got shape {x.shape}")
        out = np.full(len(x), np.nan)
        position = 0
        while position < len(x):
            take = min(len(x) - position, self.hop - self._count % self.hop)
            segment = x[position : position + take]
            if self.ready:
                out[position : position + take] = (segment - self._center) / self._scale
            self._buffer = np.concatenate((self._buffer, segment))[-self.window :]
            self._count += take
            position += take
            if self._count % self.hop == 0:
                self._refresh()
        return out

    def _refresh(self) -> None:
        finite = self._buffer[np.isfinite(self._buffer)]
        if finite.size < 2:
            return
        center, scale = robust_center_scale(finite)
        if scale > _MIN_SCALE:  # a flat window keeps the previous scale instead of exploding
            self._center, self._scale = center, scale
