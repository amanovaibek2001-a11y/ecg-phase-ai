"""Noise for the robustness experiment (step 6.10, TD-56)."""

import numpy as np
import pytest

from ecg_phase_ai.evaluation import DropBootstrap, EvaluationError, NoiseError, add_noise, conditions, measured_snr_db, roc_auc
from ecg_phase_ai.evaluation.noise import KINDS


def ecg_like(n=36000, fs=360.0):
    t = np.arange(n) / fs
    return np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.sin(2 * np.pi * 8 * t)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("snr", [24.0, 6.0])
def test_noise_has_the_requested_snr(kind, snr):
    x = ecg_like()
    assert measured_snr_db(x, add_noise(x, 360.0, kind, snr, "100")) == pytest.approx(snr, abs=0.01)


def test_noise_is_reproducible_and_depends_on_record_and_kind():
    x = ecg_like(7200)
    a = add_noise(x, 360.0, "muscle", 12, "100")
    assert np.array_equal(a, add_noise(x, 360.0, "muscle", 12, "100"))
    assert not np.array_equal(a, add_noise(x, 360.0, "muscle", 12, "101"))
    assert not np.array_equal(a, add_noise(x, 360.0, "muscle", 12, "100", seed=1))
    assert np.allclose(add_noise(x, 360.0, "muscle", 12, "100") - x, a - x)  # the same noise for every model that sees it


def test_noise_has_its_frequency():
    x = np.zeros(36000) + np.sin(np.arange(36000) / 50.0)
    n = add_noise(x, 360.0, "mains", 6, "r") - x
    spec = np.abs(np.fft.rfft(n))
    assert np.fft.rfftfreq(len(n), 1 / 360.0)[spec.argmax()] == pytest.approx(60.0, abs=0.1)
    d = add_noise(x, 360.0, "baseline", 6, "r") - x
    assert np.fft.rfftfreq(len(d), 1 / 360.0)[np.abs(np.fft.rfft(d)).argmax()] < 0.6
    m = np.abs(np.fft.rfft(add_noise(x, 360.0, "muscle", 6, "r") - x))
    freq = np.fft.rfftfreq(36000, 1 / 360.0)
    assert m[freq < 10].sum() < 0.05 * m.sum()  # almost nothing below the cut-off


def test_bad_noise_requests_are_refused():
    x = ecg_like(3600)
    with pytest.raises(NoiseError):
        add_noise(x, 360.0, "thunder", 12)
    with pytest.raises(NoiseError):
        add_noise(np.ones(3600), 360.0, "mains", 12)
    with pytest.raises(NoiseError):
        add_noise(np.r_[x[:-1], np.nan], 360.0, "mains", 12)
    with pytest.raises(NoiseError):
        add_noise(x[:4], 360.0, "mains", 12)


def test_conditions_order_and_names():
    c = conditions(["baseline", "mains"], [6, 24, 12])
    assert [x.name for x in c] == ["baseline_24dB", "baseline_12dB", "baseline_6dB", "mains_24dB", "mains_12dB", "mains_6dB"]


def make(n_rec=8, per=300, seed=0, signal=2.0):
    rng = np.random.default_rng(seed)
    y = np.tile((rng.random(per) < 0.3).astype(int), n_rec)
    r = np.repeat([f"r{i}" for i in range(n_rec)], per)
    s = rng.standard_normal(per * n_rec) + signal * y
    return s, y, r


def test_drop_bootstrap_detects_a_real_drop_and_not_an_equal_condition():
    s, y, r = make()
    ids = [f"r{i}" for i in range(8)]
    boot = DropBootstrap(s, y, r, 100, 0.95, 1, ids)
    same = boot.difference(s.copy(), y, r, roc_auc, "roc_auc")
    assert same["diff"] == 0 and same["low"] == 0 and same["high"] == 0
    rng = np.random.default_rng(5)
    worse = boot.difference(s - 2.0 * y + 0.1 * rng.standard_normal(len(s)), y, r, roc_auc, "roc_auc")  # the pathology is no longer higher
    assert worse["diff"] < -0.2 and worse["high"] < 0
    noisy_cycles = boot.difference(s[: len(s) // 2], y[: len(s) // 2], r[: len(s) // 2], roc_auc, "roc_auc")  # other cycles, fewer records
    assert "diff" in noisy_cycles


def test_drop_bootstrap_needs_two_records_and_reuses_clean_values():
    s, y, r = make(n_rec=1)
    with pytest.raises(EvaluationError):
        DropBootstrap(s, y, r, 100, 0.95, 1, ["r0"])
    s, y, r = make()
    boot = DropBootstrap(s, y, r, 50, 0.95, 1, [f"r{i}" for i in range(8)])
    boot.difference(s, y, r, roc_auc, "roc_auc")
    first = list(boot._clean["roc_auc"])
    boot.difference(s + 1, y, r, roc_auc, "roc_auc")
    assert boot._clean["roc_auc"] == first  # computed once
