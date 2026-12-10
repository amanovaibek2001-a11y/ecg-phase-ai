"""Step 4.5: phase features per cardiac cycle (V1 and V2), their masks, timing, streaming and storage."""

import json
from dataclasses import replace

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, PhaseConfig, load_config
from ecg_phase_ai.cycle_analysis import Cycle
from ecg_phase_ai.generator import generate_normal_ecg
from ecg_phase_ai.phase import FEATURE_NAMES, N_FEATURES, CycleFeatureExtractor, PhaseError, PhaseOutput, cycle_features
from ecg_phase_ai.pipeline import PhaseFeaturePipeline, compute_phase_reference, compute_reference, extract_record_features, load_phase_features, save_phase_features

FS = 360.0
CFG = load_config()


def record(seconds=40.0, hr=70.0, seed=2):
    return np.asarray(generate_normal_ecg(CFG, seconds, heart_rate_bpm=hr, seed=seed).signal, dtype=np.float64)


def make_out(n, start=0, valid=True, fvalid=True, amp=1.0):
    t = np.arange(n)
    return PhaseOutput(start, np.ones(n), np.zeros(n), np.full(n, amp), np.zeros(n), 0.1 * t, np.full(n, 10.0), np.full(n, valid), np.full(n, fvalid))


def cyc(start=300, r=450, end=600):
    return Cycle(index=3, r_sample=r, start=start, end=end, rr_prev=300, rr_next=300, detected_at=r + 30, complete_at=end + 160)


def test_feature_set_and_defaults():
    assert FEATURE_NAMES == ("amp_r", "amp_max", "amp_mean", "dphi_qrs", "f_qrs", "f_spread", "valid_share") and N_FEATURES == 7
    assert CFG.phase.qrs_half_window_s == 0.04 and CFG.phase.min_frequency_samples == 5
    for bad in (0.0, 0.5):
        with pytest.raises(ConfigError):
            PhaseConfig(qrs_half_window_s=bad)
    with pytest.raises(ConfigError):
        PhaseConfig(min_frequency_samples=1)


def test_values_on_a_simple_cycle():
    out = make_out(1000, amp=2.0)
    v, d, covered = cycle_features(out, 0, cyc(), 4.0, 14, 5, 0, 100)
    assert covered and d.all()
    assert v[0] == pytest.approx(0.5) and v[1] == pytest.approx(0.5) and v[2] == pytest.approx(0.5)  # A / reference
    assert v[3] == pytest.approx(0.1 * 28)  # unwrapped phase R+14 minus R-14
    assert v[4] == pytest.approx(10.0) and v[5] == pytest.approx(0.0) and v[6] == pytest.approx(1.0)


def test_nothing_is_invented_where_the_mask_says_not_defined():
    out = make_out(1000, valid=False, fvalid=False)
    v, d, covered = cycle_features(out, 0, cyc(), 1.0, 14, 5, 0, 100)
    assert covered and not d[:6].any() and np.all(np.isnan(v[:6]))
    assert d[6] and v[6] == 0.0  # the share of valid samples is always known
    # a single invalid sample inside the QRS window: the phase difference is not defined, the amplitudes are
    out = make_out(1000)
    out.valid[455] = False
    v, d, _ = cycle_features(out, 0, cyc(), 1.0, 14, 5, 0, 100)
    assert not d[3] and np.isnan(v[3]) and d[0] and d[1] and d[2]
    # fewer than min_frequency_samples samples with a frequency
    out = make_out(1000, fvalid=False)
    out.frequency_valid[440:443] = True
    v, d, _ = cycle_features(out, 0, cyc(), 1.0, 14, 5, 0, 100)
    assert not d[4] and not d[5] and d[3]


def test_a_cycle_outside_the_settled_output_is_not_covered():
    out = make_out(1000)
    for c in (cyc(start=50, r=200, end=350), cyc(start=700, r=850, end=1100)):  # before settled_from / beyond the output
        v, d, covered = cycle_features(out, 0, c, 1.0, 14, 5, 0, 100)
        assert not covered and not d.any() and np.all(np.isnan(v))


def test_the_shift_moves_the_cycle_and_the_window():
    out = make_out(1000)
    out.amplitude[450 + 16] = 7.0
    v0, _, _ = cycle_features(out, 0, cyc(), 1.0, 14, 5, 0, 100)
    v1, _, _ = cycle_features(out, 0, cyc(), 1.0, 14, 5, 16, 100)
    assert v0[0] == 1.0 and v1[0] == 7.0


def test_extractor_is_chunk_invariant_and_ready_at_is_not_before_the_cycle_is_known():
    x = record()
    ref = compute_reference(CFG, FS, x[: int(15 * FS)])
    phase_ref = compute_phase_reference(CFG, FS, x[: int(15 * FS)])
    tables = []
    for sizes in ([360], [37], [5000], [1]):
        if sizes == [1]:
            x_use = x[: int(12 * FS)]
        else:
            x_use = x
        p = PhaseFeaturePipeline(CFG, FS, scale=ref.scale, qrs_height=ref.qrs_height, phase_reference=phase_ref)
        rows = {"v1": [], "v2": []}
        for a in range(0, len(x_use), sizes[0]):
            _, f = p.process(x_use[a : a + sizes[0]])
            for v in rows:
                rows[v].extend(f[v])
        tables.append((len(x_use), rows))
    base = tables[0][1]
    for n_used, rows in tables[1:]:
        for v in ("v1", "v2"):
            assert len(rows[v]) > 3
            for a, b in zip(base[v], rows[v]):  # rows of the shorter stream are a prefix of the whole one
                assert a.index == b.index and a.ready_at == b.ready_at and a.covered == b.covered
                assert np.array_equal(a.defined, b.defined) and np.allclose(a.values, b.values, atol=1e-9, equal_nan=True)
    for v in ("v1", "v2"):
        assert all(r.ready_at >= r.complete_at for r in base[v])


def test_amplitude_at_r_is_about_one_for_both_variants_and_v2_is_aligned_by_its_shift():
    table, meta = extract_record_features(CFG, FS, record())
    assert meta["v2_shift_samples"] == 9 and table.covered["v1"].sum() > 30 and table.covered["v2"].sum() > 30
    for v in ("v1", "v2"):
        c = table.covered[v]
        assert 0.8 < np.nanmedian(table.values[v][c, 0]) < 1.2  # reference amplitude and amp_r are taken at the same place
        assert table.defined[v][c].all()
        assert np.all(table.values[v][c, 6] <= 1.0)
        assert np.nanmedian(table.values[v][c, 3]) > 0  # the phase grows through the QRS
        assert np.all(table.ready_at[v] >= table.complete_at)
    assert np.all(table.rr_prev > 0) and np.all(table.index[1:] == table.index[:-1] + 1)
    assert meta["feature_names"] == list(FEATURE_NAMES) and meta["narrow_band_hz"] == [3.0, 20.0]


def test_features_of_the_past_do_not_depend_on_the_future():
    x = record(seconds=40.0)
    y = x.copy()
    cut = int(25 * FS)
    y[cut:] = np.random.default_rng(1).standard_normal(len(y) - cut) * 30
    t0, _ = extract_record_features(CFG, FS, x)
    t1, _ = extract_record_features(CFG, FS, y)
    for v in ("v1", "v2"):
        safe = t0.ready_at[v] < cut  # everything the row uses has arrived by ready_at
        k = int(safe.sum())
        assert k > 5
        assert np.array_equal(t0.values[v][:k], t1.values[v][:k], equal_nan=True) and np.array_equal(t0.defined[v][:k], t1.defined[v][:k])


def test_save_and_load_keep_the_features_in_separate_files(tmp_path):
    table, meta = extract_record_features(CFG, FS, record(seconds=25.0))
    path = save_phase_features(tmp_path / "sub", "rec1", table, meta)
    assert path.name == "rec1_phase.npz" and (tmp_path / "sub" / "rec1_phase.json").is_file()
    t2, m2 = load_phase_features(tmp_path / "sub", "rec1")
    for v in ("v1", "v2"):
        assert np.array_equal(table.values[v], t2.values[v], equal_nan=True) and np.array_equal(table.defined[v], t2.defined[v])
        assert np.array_equal(table.ready_at[v], t2.ready_at[v])
    assert np.array_equal(table.r_sample, t2.r_sample) and m2["record_id"] == "rec1" and m2["n_cycles"] == meta["n_cycles"]
    assert json.loads((tmp_path / "sub" / "rec1_phase.json").read_text(encoding="utf-8"))["hilbert_length"] == 201


def test_bad_use_is_an_error():
    with pytest.raises(PhaseError):
        CycleFeatureExtractor(CFG.phase, FS, 0.0, "v1")
    with pytest.raises(PhaseError):
        CycleFeatureExtractor(CFG.phase, FS, 1.0, "v7")
    e = CycleFeatureExtractor(CFG.phase, FS, 1.0, "v1")
    e.process(make_out(500), [])
    with pytest.raises(PhaseError):
        e.process(make_out(500, start=600), [])  # a gap in the phase output
    e.reset()
    assert e.pending == 0 and e.process(make_out(500, start=0), []) == []
    # a stream too short for any reference gives a clear error, not silent NaN
    from ecg_phase_ai.preprocessing import PreprocessingError

    with pytest.raises(PreprocessingError):
        extract_record_features(CFG, FS, record(seconds=40.0)[: int(3 * FS)], reference_s=2.0)
