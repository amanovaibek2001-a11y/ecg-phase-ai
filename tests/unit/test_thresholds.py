"""Phase 5, step 5.5: thresholds on the anomaly score."""

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, ThresholdConfig, load_config
from ecg_phase_ai.detection import (
    ThresholdError,
    adaptive_ratio,
    apply_threshold,
    best_f1_threshold,
    fixed_threshold,
    mean_std_threshold,
    percentile_threshold,
)

CFG = ThresholdConfig()


def test_config_defaults_and_limits():
    c = load_config().thresholds
    assert (c.fixed_value, c.percentile, c.std_factor, c.adaptive_cycles, c.adaptive_min_ratio, c.adaptive_max_ratio) == (1.0, 99.0, 3.0, 30, 0.5, 2.0)
    for bad in ({"fixed_value": 0.0}, {"percentile": 50.0}, {"percentile": 101.0}, {"std_factor": 0.0}, {"adaptive_cycles": 4}, {"adaptive_min_ratio": 0.0},
                {"adaptive_min_ratio": 1.5}, {"adaptive_max_ratio": 0.9}):
        with pytest.raises(ConfigError):
            ThresholdConfig(**bad)


def test_statistical_thresholds():
    x = np.arange(1, 101, dtype=float)  # 1..100
    assert percentile_threshold(x, CFG) == pytest.approx(np.percentile(x, 99))
    assert mean_std_threshold(x, CFG) == pytest.approx(x.mean() + 3 * x.std())
    assert fixed_threshold(ThresholdConfig(fixed_value=2.5)) == 2.5
    for fn in (percentile_threshold, mean_std_threshold):
        with pytest.raises(ThresholdError):
            fn([1.0], CFG)
        with pytest.raises(ThresholdError):
            fn([1.0, np.nan, 2.0], CFG)


def test_best_f1_threshold_separates_two_groups_and_matches_brute_force():
    rng = np.random.default_rng(0)
    s = np.concatenate([rng.normal(1.0, 0.3, 300), rng.normal(2.0, 0.5, 60)])
    y = np.r_[np.zeros(300, bool), np.ones(60, bool)]
    t = best_f1_threshold(s, y)
    best = max(apply_threshold(s, y, c).f1 for c in np.unique(s))
    assert apply_threshold(s, y, t).f1 == pytest.approx(best)
    assert 1.2 < t < 2.4
    perfect = best_f1_threshold([0.1, 0.2, 0.3, 5.0, 6.0], [0, 0, 0, 1, 1])
    assert perfect == 5.0 and apply_threshold([0.1, 0.2, 0.3, 5.0, 6.0], [0, 0, 0, 1, 1], perfect).f1 == 1.0


def test_best_f1_threshold_handles_ties_and_refuses_one_class():
    t = best_f1_threshold([1, 1, 1, 2, 2], [0, 1, 0, 1, 1])
    assert t in (1.0, 2.0)
    with pytest.raises(ThresholdError, match="both"):
        best_f1_threshold([1, 2, 3], [0, 0, 0])
    with pytest.raises(ThresholdError, match="both"):
        best_f1_threshold([1, 2, 3], [1, 1, 1])
    with pytest.raises(ThresholdError, match="length"):
        best_f1_threshold([1, 2, 3], [0, 1])


def test_apply_threshold_counts_and_per_cycle_thresholds():
    s = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    y = np.array([0, 0, 1, 0, 1], bool)
    o = apply_threshold(s, y, 1.5)  # flags 1.5, 2.0, 3.0 (score at the threshold is flagged)
    assert (o.n, o.n_pathology, o.flagged_normal, o.flagged_pathology) == (5, 2, 1, 2)
    assert o.recall == 1.0 and o.fpr == pytest.approx(1 / 3) and o.precision == pytest.approx(2 / 3) and o.f1 == pytest.approx(0.8)
    per_cycle = apply_threshold(s, y, np.array([9, 9, 1.0, 9, 9]))
    assert per_cycle.flagged_pathology == 1 and per_cycle.flagged_normal == 0
    empty = apply_threshold([1.0], [False], 5.0)
    assert np.isnan(empty.recall) and np.isnan(empty.precision) and empty.fpr == 0.0
    with pytest.raises(ThresholdError):
        apply_threshold([1.0, np.inf], [0, 1], 1.0)


def test_adaptive_ratio_scales_and_is_limited():
    assert adaptive_ratio([2.0] * 30, 1.0, CFG) == 2.0  # twice the reference, at the limit
    assert adaptive_ratio([10.0] * 30, 1.0, CFG) == 2.0  # capped
    assert adaptive_ratio([0.01] * 30, 1.0, CFG) == 0.5
    assert adaptive_ratio([1.2] * 30, 1.0, CFG) == pytest.approx(1.2)
    assert adaptive_ratio([1.0, 1.0, 1.0], 1.0, CFG) == 1.0  # too few cycles: no information
    assert adaptive_ratio([5.0] * 30, 0.0, CFG) == 1.0
    assert adaptive_ratio([1.0] * 20 + [100.0] * 50, 1.0, CFG) == 1.0  # only the first 30 cycles count: median of 20 ones and 10 hundreds is 1
    assert adaptive_ratio([1.0] * 10 + [100.0] * 50, 1.0, CFG) == 2.0  # median of 10 ones and 20 hundreds is 100: capped
