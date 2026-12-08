"""One-to-one matching of detected beats with true beats (used to measure the R-peak detector)."""

from __future__ import annotations

import numpy as np


def match_beats(truth, found, tolerance: int):
    """Match sorted position arrays one to one within `tolerance` samples.

    Returns (pairs, unmatched truth, unmatched found): `pairs` are (index in truth, index in found), the other two
    are lists of indices. A true beat and a detection are paired if they are the nearest unmatched neighbours and
    closer than the tolerance. Both inputs must be sorted in ascending order.
    """
    truth = np.asarray(truth)
    found = np.asarray(found)
    pairs, i, j = [], 0, 0
    while i < len(truth) and j < len(found):
        delta = found[j] - truth[i]
        if abs(delta) <= tolerance:
            pairs.append((i, j))
            i += 1
            j += 1
        elif delta < -tolerance:
            j += 1
        else:
            i += 1
    matched_t = {a for a, _ in pairs}
    matched_f = {b for _, b in pairs}
    return pairs, [k for k in range(len(truth)) if k not in matched_t], [k for k in range(len(found)) if k not in matched_f]
