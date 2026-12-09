"""The causal pipeline: chunk-invariance, causality, bad input, no drift from the separate modules (TD-05, TD-30)."""

from dataclasses import replace

import numpy as np
import pytest

from ecg_phase_ai.config import load_config
from ecg_phase_ai.cycle_analysis import CycleBuilder, RPeakDetector
from ecg_phase_ai.generator import generate_normal_ecg
from ecg_phase_ai.pipeline import Pipeline, compute_reference
from ecg_phase_ai.preprocessing import CausalFilter, FrozenNormalizer, PreprocessingError, QualityAssessor

FS = 360.0


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return load_config(tmp_path_factory.mktemp("empty"))


@pytest.fixture(scope="module")
def ecg(cfg):
    sim = generate_normal_ecg(cfg, 90.0, seed=11)
    return np.asarray(sim.signal, dtype=float), np.asarray(sim.r_samples)


@pytest.fixture(scope="module")
def scale(cfg, ecg):
    """Reference amplitudes of the first 15 s (named `scale` for the many tests that pass it on)."""
    return compute_reference(cfg, FS, ecg[0][: int(15 * FS)])


def run(cfg, scale, x, sizes=(360,)):
    """Whole stream through the pipeline cut into chunks of the given sizes: (signal, bad, blocks, beats, cycles)."""
    pipe = Pipeline(cfg, scale=scale.scale, qrs_height=scale.qrs_height)
    signal, bad, blocks, beats, cycles, pos, i = [], [], [], [], [], 0, 0
    while pos < len(x):
        n = sizes[i % len(sizes)]
        out = pipe.process(x[pos : pos + n])
        assert out.start == pos and len(out.signal) == len(out.bad) == len(x[pos : pos + n])
        signal.append(out.signal)
        bad.append(out.bad)
        blocks += out.blocks
        beats += out.beats
        cycles += out.cycles
        pos += n
        i += 1
    assert pipe.samples_seen == len(x)
    return np.concatenate(signal), np.concatenate(bad), blocks, beats, cycles


def test_pipeline_finds_the_beats_and_cycles_of_a_normal_record(cfg, ecg, scale):
    x, truth = ecg
    signal, bad, blocks, beats, cycles = run(cfg, scale, x)
    found = np.array([b.sample for b in beats])
    limit = len(x) - int(0.5 * FS)
    tolerance = int(round(0.05 * FS))
    hit = sum(bool(np.any(np.abs(found - t) <= tolerance)) for t in truth if t < limit)
    assert hit >= 0.99 * np.sum(truth < limit)
    assert len(cycles) == len(beats) - 2
    assert len(blocks) == len(x) // int(round(cfg.preprocessing.quality_block_s * FS))
    assert [b.start_sample for b in blocks] == sorted(b.start_sample for b in blocks) and blocks[0].start_sample == 0
    assert not bad.any() and np.all(np.isfinite(signal))


@pytest.mark.parametrize("sizes", [(1,), (7,), (36, 72), (1000, 13, 250), (32400,)])
def test_result_does_not_depend_on_the_chunk_size(cfg, ecg, scale, sizes):
    x = ecg[0][:3600] if sizes == (1,) else ecg[0][:32400]  # one sample at a time is slow: a shorter stretch
    reference = run(cfg, scale, x, (360,))
    other = run(cfg, scale, x, sizes)
    np.testing.assert_allclose(other[0], reference[0], atol=1e-12)
    assert np.array_equal(other[1], reference[1])
    assert other[2] == reference[2]  # quality blocks
    assert other[3] == reference[3]  # beats
    assert other[4] == reference[4]  # cycles


def test_future_samples_do_not_change_the_past(cfg, ecg, scale):
    x = ecg[0][:36000].copy()
    cut = 20000
    changed = x.copy()
    changed[cut:] = np.random.default_rng(0).normal(0.0, 5.0, len(x) - cut)  # a different future
    a, b = run(cfg, scale, x), run(cfg, scale, changed)
    np.testing.assert_allclose(a[0][:cut], b[0][:cut], atol=1e-12)
    assert [q for q in a[2] if q.end_sample <= cut] == [q for q in b[2] if q.end_sample <= cut]
    assert [e for e in a[3] if e.detected_at < cut] == [e for e in b[3] if e.detected_at < cut]
    assert [c for c in a[4] if c.complete_at < cut] == [c for c in b[4] if c.complete_at < cut]
    assert any(e.detected_at < cut for e in a[3]) and any(c.complete_at < cut for c in a[4])


def test_pipeline_equals_the_separate_modules(cfg, ecg, scale):
    """The pipeline must not drift from the modules it joins (TD-05)."""
    x = ecg[0]
    filt = CausalFilter(cfg.preprocessing, FS).process(x)
    beats = RPeakDetector(cfg.rpeak, FS).process(filt.raw)
    blocks = QualityAssessor(cfg.preprocessing, FS, scale.scale, qrs_height=scale.qrs_height).process(filt.raw, filt.bad)
    cycles = CycleBuilder().process(beats)
    result = run(cfg, scale, x, (500,))
    np.testing.assert_allclose(result[0], filt.signal, atol=1e-12)
    assert result[2] == blocks and result[3] == beats and result[4] == cycles


def test_gaps_in_the_input_are_flagged_and_do_not_stop_the_stream(cfg, ecg, scale):
    x = ecg[0][:36000].copy()
    x[10000:10500] = np.nan
    x[20000] = np.inf
    signal, bad, blocks, beats, cycles = run(cfg, scale, x)
    assert bad[10000:10500].all() and bad[20000] and bad.sum() == 501
    assert np.all(np.isfinite(signal))
    assert any("gaps" in b.reasons for b in blocks)
    assert any(e.sample > 25000 for e in beats)  # the stream goes on after the gap


def test_empty_chunk_and_bad_input(cfg, scale):
    pipe = Pipeline(cfg, scale=scale.scale, qrs_height=scale.qrs_height)
    out = pipe.process([])
    assert len(out.signal) == 0 and out.beats == [] and out.cycles == [] and out.blocks == []
    assert pipe.samples_seen == 0
    with pytest.raises(PreprocessingError):
        pipe.process(np.zeros((3, 3)))
    assert pipe.samples_seen == 0  # a refused chunk is not counted


@pytest.mark.parametrize("bad_scale", [0.0, -1.0, float("nan"), float("inf")])
def test_a_wrong_reference_amplitude_is_refused(cfg, bad_scale):
    with pytest.raises(PreprocessingError):
        Pipeline(cfg, scale=bad_scale, qrs_height=1.0)
    with pytest.raises(PreprocessingError):
        Pipeline(cfg, scale=1.0, qrs_height=bad_scale)


def test_wrong_sampling_rate_is_refused(cfg, scale):
    for fs in (0.0, -360.0, float("nan")):
        with pytest.raises(PreprocessingError):
            Pipeline(cfg, fs, scale=scale.scale, qrs_height=scale.qrs_height)


def test_reset_starts_a_new_stream(cfg, ecg, scale):
    x = ecg[0][:7200]
    pipe = Pipeline(cfg, scale=scale.scale, qrs_height=scale.qrs_height)
    first = pipe.process(x)
    pipe.reset()
    assert pipe.samples_seen == 0
    again = pipe.process(x)
    assert again.start == 0 and again.beats == first.beats and again.cycles == first.cycles and again.blocks == first.blocks


def test_other_sampling_rate_works(cfg):
    sim = generate_normal_ecg(replace(cfg, signal=replace(cfg.signal, sampling_rate_hz=250.0)), 60.0, seed=2)
    x = np.asarray(sim.signal, dtype=float)
    ref = compute_reference(cfg, 250.0, x[: int(15 * 250)])
    pipe = Pipeline(cfg, 250.0, scale=ref.scale, qrs_height=ref.qrs_height)
    out = pipe.process(x)
    assert len(out.beats) >= 0.95 * len(sim.r_samples) and len(out.cycles) == len(out.beats) - 2


def test_compute_reference_gives_scale_and_r_height(cfg, ecg):
    ref = compute_reference(cfg, FS, ecg[0][: int(15 * FS)])
    assert ref.scale > 0 and ref.n_beats >= 10
    # the median R height follows the signal: twice the amplitude, twice the height; the scale follows too
    twice = compute_reference(cfg, FS, 2.0 * ecg[0][: int(15 * FS)])
    assert twice.qrs_height == pytest.approx(2.0 * ref.qrs_height, rel=1e-6)
    assert twice.scale == pytest.approx(2.0 * ref.scale, rel=1e-6)


def test_compute_reference_needs_beats(cfg):
    with pytest.raises(PreprocessingError, match="R peaks"):
        compute_reference(cfg, FS, 0.01 * np.sin(np.arange(15 * 360) * 0.001))
