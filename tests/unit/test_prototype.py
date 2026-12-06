"""Helpers of the technical prototype (TD-17)."""

import pytest

from ecg_phase_ai.streaming._prototype import decimate, snapshot_age_seconds
from ecg_phase_ai.utils import utc_now_iso


def test_decimate_keeps_short_input():
    values, stride = decimate([1.0, 2.0, 3.0], 10)
    assert values == [1.0, 2.0, 3.0]
    assert stride == 1


def test_decimate_limits_points():
    values, stride = decimate(list(range(1800)), 1000)
    assert stride == 2
    assert len(values) <= 1000


def test_decimate_rejects_bad_limit():
    with pytest.raises(ValueError):
        decimate([1.0], 0)


def test_snapshot_age_is_small_for_now():
    assert 0.0 <= snapshot_age_seconds(utc_now_iso()) < 1.0
