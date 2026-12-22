"""Sources and ring buffer of the real-time engine (step 7.1, TD-57)."""

import numpy as np
import pytest

from ecg_phase_ai.streaming import ArraySource, Chunk, RingBuffer, StreamError, file_playback, synthetic_live


def ramp(n=1000):
    return np.arange(n, dtype=np.float64)


@pytest.mark.parametrize("chunk_ms", [20.0, 50.0, 100.0, 37.0, 1.0, 5000.0])
def test_chunks_put_together_give_the_signal_without_gaps(chunk_ms):
    x = np.random.default_rng(1).standard_normal(1234)
    src = ArraySource(x, 360.0, chunk_ms, paced=False)
    chunks = list(src)
    assert chunks[0].start == 0 and all(a.stop == b.start for a, b in zip(chunks, chunks[1:]))
    assert np.array_equal(np.concatenate([c.samples for c in chunks]), x) and chunks[-1].stop == len(x)
    assert all(len(c.samples) == src.chunk_n for c in chunks[:-1]) and src.read() is None


def test_chunk_is_a_copy_and_nan_is_passed_on():
    x = ramp(100)
    x[5] = np.nan
    src = ArraySource(x, 100.0, 100.0, paced=False)
    c = src.read()
    c.samples[0] = 99
    assert x[0] == 0 and np.isnan(c.samples[5])


def test_pacing_waits_until_the_last_sample_exists_and_counts_late_chunks():
    t = [0.0]
    waited = []

    def sleep(d):
        waited.append(d)
        t[0] += d

    src = ArraySource(ramp(360), 360.0, 250.0, clock=lambda: t[0], sleep=sleep)  # chunk 90 samples = 0.25 s; 4 chunks
    assert src.chunk_n == 90
    src.read()
    assert waited == [pytest.approx(0.25)]
    src.read()
    assert waited[1] == pytest.approx(0.25)
    t[0] += 1.0  # the consumer was slow: the next chunk is already late
    src.read()
    assert src.late_chunks == 1 and src.max_lateness_s == pytest.approx(0.75)
    fast = ArraySource(ramp(360), 360.0, 250.0, speed=10.0, clock=lambda: t[0], sleep=sleep)
    waited.clear()
    fast.read()
    assert waited == [pytest.approx(0.025)]  # speed 10: ten times faster than real time


def test_reset_and_close():
    src = ArraySource(ramp(100), 100.0, 100.0, paced=False)
    list(src)
    src.reset()
    assert src.read().start == 0 and src.late_chunks == 0
    src.close()
    with pytest.raises(StreamError, match="closed"):
        src.read()


@pytest.mark.parametrize("kwargs, message", [
    ({"signal": []}, "empty"), ({"signal": np.zeros((3, 3))}, "one-dimensional"), ({"signal": ["a", "b"]}, "not numeric"),
    ({"signal": ramp(10), "fs": 0}, "sampling rate"), ({"signal": ramp(10), "fs": float("nan")}, "sampling rate"),
    ({"signal": ramp(10), "chunk_ms": 0}, "chunk_ms"), ({"signal": ramp(10), "speed": -1}, "speed"),
])
def test_bad_source_settings_are_refused(kwargs, message):
    args = {"signal": ramp(10), "fs": 360.0, "chunk_ms": 50.0, **kwargs}
    with pytest.raises(StreamError, match=message):
        ArraySource(**args)


def test_file_playback_npz_csv_and_errors(tmp_path):
    np.savez(tmp_path / "a.npz", signal=ramp(50), fs=100.0)
    assert file_playback(tmp_path / "a.npz", 100.0, paced=False).fs == 100.0
    np.savez(tmp_path / "b.npz", signal=ramp(50))
    with pytest.raises(StreamError, match="sampling rate is unknown"):
        file_playback(tmp_path / "b.npz", 100.0)
    assert len(file_playback(tmp_path / "b.npz", 100.0, fs=200.0, paced=False)) == 50
    (tmp_path / "c.csv").write_text("1\n2\n3\n", encoding="utf-8")
    assert len(file_playback(tmp_path / "c.csv", 100.0, fs=100.0, paced=False)) == 3
    (tmp_path / "d.csv").write_text("1\nabc\n", encoding="utf-8")
    with pytest.raises(StreamError, match="column of numbers"):
        file_playback(tmp_path / "d.csv", 100.0, fs=100.0)
    with pytest.raises(StreamError, match="not found"):
        file_playback(tmp_path / "none.npz", 100.0)
    (tmp_path / "e.dat").write_text("1", encoding="utf-8")
    with pytest.raises(StreamError, match="unknown file type"):
        file_playback(tmp_path / "e.dat", 100.0, fs=100.0)
    with pytest.raises(StreamError, match="no array"):
        file_playback(tmp_path / "a.npz", 100.0, key="x")


def test_synthetic_live_uses_the_generator_and_the_streaming_config():
    from ecg_phase_ai.config import load_config

    cfg = load_config()
    a, b = synthetic_live(cfg, 5.0, seed=3, paced=False), synthetic_live(cfg, 5.0, seed=3, paced=False)
    assert np.array_equal(a.signal, b.signal) and a.duration_s == pytest.approx(5.0, abs=1 / a.fs) and a.chunk_n == round(cfg.streaming.chunk_ms / 1000 * a.fs)


def chunks_of(x, n):
    return [Chunk(i, x[i:i + n], 1.0) for i in range(0, len(x), n)]


@pytest.mark.parametrize("cap, n", [(100, 7), (100, 100), (100, 250), (64, 64), (10, 3), (1, 1)])
def test_ring_buffer_keeps_the_latest_samples_for_any_chunk_size(cap, n):
    x = ramp(1000)
    rb = RingBuffer(cap)
    for c in chunks_of(x, n):
        rb.push(c)
        assert np.array_equal(rb.latest(cap), x[max(0, rb.total - cap):rb.total])
        assert rb.oldest == max(0, rb.total - cap)
    assert rb.total == 1000 and np.array_equal(rb.window(rb.oldest, rb.total), x[-cap:])


def test_ring_buffer_reader_takes_each_sample_once_and_lost_samples_are_counted():
    x = ramp(1000)
    rb, got = RingBuffer(100), []
    for i, c in enumerate(chunks_of(x, 10), 1):
        rb.push(c)
        if i % 3 == 0:  # reads every 30 samples: nothing is lost
            got.append(rb.read_new()[1])
    got.append(rb.read_new()[1])
    assert rb.lost == 0 and np.array_equal(np.concatenate(got), x)
    rb2, taken = RingBuffer(100), 0
    for i, c in enumerate(chunks_of(x, 10), 1):
        rb2.push(c)
        if i % 25 == 0:  # reads every 250 samples with 100 kept: 150 are overwritten each time
            s, d = rb2.read_new()
            assert s == rb2.total - len(d) and np.array_equal(d, x[s:s + len(d)])
            taken += len(d)
    taken += len(rb2.read_new()[1])
    assert rb2.lost > 0 and taken + rb2.lost == rb2.total == 1000


def test_ring_buffer_refuses_gaps_wrong_windows_and_bad_sizes():
    rb = RingBuffer(10)
    rb.push(Chunk(0, ramp(6), 1.0))
    with pytest.raises(StreamError, match="gap or an overlap"):
        rb.push(Chunk(7, ramp(3), 1.0))
    with pytest.raises(StreamError, match="gap or an overlap"):
        rb.push(Chunk(5, ramp(3), 1.0))
    with pytest.raises(StreamError, match="empty chunk"):
        rb.push(Chunk(6, np.zeros(0), 1.0))
    with pytest.raises(StreamError, match="do not exist yet"):
        rb.window(0, 7)
    with pytest.raises(StreamError, match="empty window"):
        rb.window(3, 3)
    rb.push(Chunk(6, ramp(10), 1.0))
    with pytest.raises(StreamError, match="overwritten"):
        rb.window(0, 5)
    for bad in (0, -3, 2.5, True, "9"):
        with pytest.raises(StreamError):
            RingBuffer(bad)
    assert RingBuffer.for_seconds(30.0, 360.0).capacity == 10800
    with pytest.raises(StreamError):
        RingBuffer.for_seconds(0, 360.0)
    rb.reset()
    assert rb.total == 0 and rb.lost == 0 and len(rb.latest(5)) == 0 and rb.fill_ratio == 0.0
