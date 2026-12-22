"""Step 7.2 (TD-58): the streaming scorer gives the same scores as the offline path, for any chunk size."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ecg_phase_ai.config import TrainingConfig, load_config  # noqa: E402
from ecg_phase_ai.features import build_cycle_set, normal_train_mask  # noqa: E402
from ecg_phase_ai.generator import generate_normal_ecg  # noqa: E402
from ecg_phase_ai.models.autoencoder import ConvAutoencoder, DenseAutoencoder  # noqa: E402
from ecg_phase_ai.models.base import usable_rows  # noqa: E402
from ecg_phase_ai.features import ready_at  # noqa: E402
from ecg_phase_ai.pipeline import extract_record_features  # noqa: E402
from ecg_phase_ai.streaming import ArraySource, StreamError, StreamingScorer  # noqa: E402

FS = 360.0


def labeler(starts, stops, r):
    n = len(r)
    return np.zeros(n, np.int8), np.zeros(n, np.int16), np.zeros(n, np.int8), np.full(n, "", dtype="U2")


def record(cfg, seed, seconds=50.0):
    x = generate_normal_ecg(cfg, seconds, heart_rate_bpm=70.0, seed=seed).signal.astype(np.float64)
    table, meta = extract_record_features(cfg, FS, x)
    return x, build_cycle_set(cfg, f"r{seed}", "synthetic", FS, x, table, meta, labeler=labeler)


@pytest.fixture(scope="module")
def world():
    cfg = load_config()
    train = [record(cfg, s)[1] for s in (41, 42)]
    items = [(cs, np.flatnonzero(normal_train_mask(cs, "v1"))) for cs in train]
    tc = TrainingConfig(epochs=3, batch_size=32, learning_rate=1e-3, patience=3)
    models = {}
    for key, cls, inp in (("dense_a", DenseAutoencoder, "a"), ("conv_c", ConvAutoencoder, "c"), ("dense_b", DenseAutoencoder, "b")):
        models[key] = cls(cfg.model, tc, inp, "v1", seed=7, device="cpu").fit(items, items)
    x, cs = record(cfg, 43)
    return cfg, models, x, cs


def run(cfg, model, x, chunk_ms):
    sc = StreamingScorer(cfg, FS, model)
    out = []
    for c in ArraySource(x, FS, chunk_ms, paced=False):
        out += sc.feed(c)
    return sc, out, sc.finish()


@pytest.mark.parametrize("key", ["dense_a", "conv_c", "dense_b"])
@pytest.mark.parametrize("chunk_ms", [50.0, 37.0, 1000.0])
def test_streaming_scores_equal_the_offline_scores(world, key, chunk_ms):
    cfg, models, x, cs = world
    model = models[key]
    sc, out, tail = run(cfg, model, x, chunk_ms)
    use = usable_rows(cs, model.input_variant, model.phase_variant)
    rows = np.flatnonzero(use)
    off = np.asarray(model.score(cs, rows), dtype=np.float64)
    got = {c.index: c for c in out if c.scorable}
    assert sorted(got) == sorted(cs.index[rows].tolist())  # the same cycles are scored, none more, none less
    stream = np.array([got[int(i)].score for i in cs.index[rows]])
    assert np.allclose(stream, off, rtol=1e-4, atol=1e-7)
    known = ready_at(cs, model.input_variant, "v1")[rows]
    assert np.array_equal(np.array([got[int(i)].known_at for i in cs.index[rows]]), known)
    assert all(c.scored_at > c.known_at - 1 for c in out) and all(np.isnan(c.score) for c in out if not c.scorable)
    assert [c.index for c in out] == sorted(c.index for c in out) and not any(c.scorable for c in tail)


def test_nothing_is_scored_during_the_warm_up_and_then_everything_at_once(world):
    cfg, models, x, cs = world
    sc = StreamingScorer(cfg, FS, models["dense_a"])
    first = []
    for c in ArraySource(x[: int(14.9 * FS)], FS, 100.0, paced=False):
        first += sc.feed(c)
    assert first == [] and not sc.ready and sc.n_scored == 0
    for c in ArraySource(x[int(14.9 * FS):], FS, 100.0, paced=False):
        pass
    sc.reset()
    got = []
    for c in ArraySource(x, FS, 100.0, paced=False):
        r = sc.feed(c)
        if sc.ready and not got and r:
            assert len(r) > 5 and sc.total >= int(15.0 * FS)  # the cycles of the warm-up arrive together
        got += r
    assert sc.ready and len(got) > 30 and len(sc.feed_seconds) > 0 and sc.score_seconds > 0


def test_a_gap_a_wrong_rate_and_models_of_windows_are_refused(world):
    cfg, models, x, cs = world
    sc = StreamingScorer(cfg, FS, models["dense_a"])
    chunks = list(ArraySource(x[:2000], FS, 100.0, paced=False))
    sc.feed(chunks[0])
    with pytest.raises(StreamError, match="gap or an overlap"):
        sc.feed(chunks[2])
    with pytest.raises(StreamError, match="sampling rate"):
        sc.feed(type(chunks[1])(chunks[1].start, chunks[1].samples, 250.0))
    with pytest.raises(StreamError):
        StreamingScorer(cfg, 0.0, models["dense_a"])

    class Windows:
        input_variant, phase_variant, context_k = "a", "v1", 5

    with pytest.raises(StreamError, match="K > 1"):
        StreamingScorer(cfg, FS, Windows())


def test_reset_starts_a_new_stream_with_the_same_result(world):
    cfg, models, x, cs = world
    sc = StreamingScorer(cfg, FS, models["dense_a"])
    a = []
    for c in ArraySource(x, FS, 200.0, paced=False):
        a += sc.feed(c)
    sc.reset()
    b = []
    for c in ArraySource(x, FS, 200.0, paced=False):
        b += sc.feed(c)
    assert [(c.index, c.score) for c in a] == [(c.index, c.score) for c in b]
