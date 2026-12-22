"""Phase 6, step 6.9 (TD-55): LSTM and CNN-LSTM autoencoders of K consecutive cycles."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ecg_phase_ai.config import ConfigError, ModelConfig, TrainingConfig, load_config  # noqa: E402
from ecg_phase_ai.features import build_cycle_set, context_indices, normal_train_mask  # noqa: E402
from ecg_phase_ai.generator import generate_normal_ecg  # noqa: E402
from ecg_phase_ai.models import ModelError, load_model_checked  # noqa: E402
from ecg_phase_ai.models.autoencoder import ConvAutoencoder, ConvNet, load_autoencoder, save_autoencoder  # noqa: E402
from ecg_phase_ai.models.sequence import CnnLstmAutoencoder, CnnLstmNet, LstmAutoencoder, LstmNet, build_sequence_net  # noqa: E402
from ecg_phase_ai.pipeline import extract_record_features  # noqa: E402

FS = 360.0


@pytest.fixture(scope="module")
def sets():
    cfg = load_config()
    out = []
    for seed in (31, 32, 33):
        sim = generate_normal_ecg(cfg, 60.0, heart_rate_bpm=70.0, seed=seed)
        x = sim.signal.astype(np.float64)
        table, meta = extract_record_features(cfg, FS, x)

        def labeler(starts, stops, r):
            n = len(r)
            return np.zeros(n, np.int8), np.zeros(n, np.int16), np.zeros(n, np.int8), np.full(n, "", dtype="U2")

        out.append(build_cycle_set(cfg, f"r{seed}", "synthetic", FS, x, table, meta, labeler=labeler))
    return cfg, out


def items_of(cs_list, pv=None):
    return [(cs, np.flatnonzero(normal_train_mask(cs, pv))) for cs in cs_list]


def fast(**kw):
    return TrainingConfig(**{"epochs": 5, "batch_size": 32, "learning_rate": 1e-3, "patience": 3, **kw})


KINDS = [(LstmAutoencoder, "a", "v1"), (LstmAutoencoder, "b", "v2"), (CnnLstmAutoencoder, "a", "v1"), (CnnLstmAutoencoder, "c", "v1")]


def test_config_has_lstm_sizes_with_limits():
    c = load_config().model
    assert (c.lstm_embed, c.lstm_hidden, c.lstm_latent) == (64, 64, 16)
    for bad in ({"lstm_embed": 1}, {"lstm_hidden": 0}, {"lstm_latent": 1}):
        with pytest.raises(ConfigError):
            ModelConfig(**bad)


def test_conv_net_encode_decode_is_the_old_forward():
    net = ConvNet(252, 2, [16, 32, 64], [7, 7, 5], 16, 16).eval()
    x = torch.randn(4, 254)
    assert torch.equal(net(x), net.decode(net.encode(x))) and net.encode(x).shape == (4, 16)


@pytest.mark.parametrize("k", [1, 5, 10])
def test_nets_keep_the_shape_of_the_window(k):
    x = torch.randn(3, k * 254)
    assert LstmNet(k, 254, 64, 64, 16)(x).shape == x.shape
    assert CnnLstmNet(k, 252, 2, [16, 32, 64], [7, 7, 5], 16, 16, 64, 16)(x).shape == x.shape


def test_context_k_must_be_a_positive_integer(sets):
    cfg, _ = sets
    for bad in (0, -1, 2.5, True, None):
        with pytest.raises(ModelError, match="context_k"):
            LstmAutoencoder(cfg.model, fast(), "a", context_k=bad)
    with pytest.raises(ModelError, match="ECG window"):
        CnnLstmAutoencoder(cfg.model, fast(), "b", context_k=3)


def test_training_windows_hold_only_clean_cycles_in_a_row(sets):
    cfg, ss = sets
    model = LstmAutoencoder(cfg.model, fast(), "a", context_k=3, device="cpu")
    model.window_n, model.fs = 252, FS
    cs = ss[0]
    rows = np.flatnonzero(normal_train_mask(cs))
    mask = np.zeros(len(cs), bool)
    mask[rows] = True
    from ecg_phase_ai.models.base import Standardizer, signal_columns, stack
    model.standardizer = Standardizer(signal_columns("a", 252)).fit(stack([(cs, rows)], "a"))
    full = model._windows_of_clean([(cs, rows)])
    assert full.shape == (len(context_indices(cs, 3, mask)), 3 * 254)
    cut = rows[rows != rows[10]]  # one cycle left out: the 3 windows that contain it are gone
    assert len(model._windows_of_clean([(cs, cut)])) == len(full) - 3
    assert len(LstmAutoencoder(cfg.model, fast(), "a", context_k=1)._windows_of_clean([(cs, [])])) == 0


@pytest.mark.parametrize("cls,variant,pv", KINDS)
@pytest.mark.parametrize("k", [1, 3])
def test_sequence_autoencoder_scores_perturbed_windows_higher_and_roundtrips(sets, tmp_path, cls, variant, pv, k):
    cfg, ss = sets
    use = pv if variant != "a" else None
    model = cls(cfg.model, fast(epochs=10), variant, pv, context_k=k, seed=3, device="cpu").fit(items_of(ss[:2], use), items_of(ss[2:], use))
    assert model.kind in ("lstm_ae", "cnn_lstm_ae") and model.architecture["k"] == k
    rows = np.flatnonzero(normal_train_mask(ss[2], use))
    clean = model.score(ss[2], rows)
    assert clean.shape == (len(rows),)
    assert np.isnan(clean[:k - 1]).all() and np.isfinite(clean[k - 1:]).all()  # the first k - 1 cycles have no complete window
    assert np.array_equal(~np.isnan(clean), model.scorable(ss[2])[rows])
    saved = ss[2].segments.copy(), ss[2].rr_next.copy(), ss[2].values[pv][rows].copy()
    try:
        ss[2].segments[rows] = ss[2].segments[rows] * 3.0 + 1.0
        ss[2].values[pv][rows] = ss[2].values[pv][rows] * 5.0  # the input B has no ECG window: its features are changed too
        worse = model.score(ss[2], rows)
    finally:
        ss[2].segments[:], ss[2].rr_next[:], ss[2].values[pv][rows] = saved
    assert np.nanmedian(worse) > np.nanmedian(clean)
    save_autoencoder(tmp_path / "m", model, config=cfg, extra={"branch": "x"})
    back = load_autoencoder(tmp_path / "m", cfg.model, cfg.training)
    assert type(back) is cls and back.context_k == k and back.architecture == model.architecture
    assert np.allclose(back.score(ss[2], rows), clean, rtol=1e-5, atol=1e-9, equal_nan=True)
    assert model.metadata()["context_k"] == k and model.params()["n_windows"] > 0 and torch.load(tmp_path / "m.pt", weights_only=True)["context_k"] == k


def test_registry_loads_a_sequence_model_with_the_compatibility_check(sets, tmp_path):
    cfg, ss = sets
    model = LstmAutoencoder(cfg.model, fast(), "a", context_k=2, device="cpu").fit(items_of(ss[:2]), items_of(ss[2:]))
    save_autoencoder(tmp_path / "m", model, config=cfg)
    back = load_model_checked(tmp_path / "m", cfg)
    assert isinstance(back, LstmAutoencoder) and back.context_k == 2


def test_a_gap_in_the_record_leaves_the_cycles_around_it_unscored(sets):
    cfg, ss = sets
    model = LstmAutoencoder(cfg.model, fast(), "a", context_k=3, device="cpu").fit(items_of(ss[:2]), items_of(ss[2:]))
    cs = ss[2]
    saved = cs.index.copy()
    try:
        cs.index[30:] += 5  # cycle 30 does not follow cycle 29
        ok = model.scorable(cs)
    finally:
        cs.index[:] = saved
    assert not ok[30] and not ok[31] and ok[32] and ok[29] and not ok[0] and not ok[1] and ok[2]


def test_same_seed_gives_the_same_scores_and_a_wrong_set_is_refused(sets):
    cfg, ss = sets
    runs = [CnnLstmAutoencoder(cfg.model, fast(epochs=3), "a", context_k=2, seed=9, device="cpu").fit(items_of(ss[:2]), items_of(ss[2:])) for _ in range(2)]
    rows = np.flatnonzero(normal_train_mask(ss[2]))
    assert np.array_equal(runs[0].score(ss[2], rows), runs[1].score(ss[2], rows), equal_nan=True)
    with pytest.raises(ModelError, match="early stopping needs"):
        CnnLstmAutoencoder(cfg.model, fast(), "a", context_k=2, device="cpu").fit(items_of(ss[:2]))
    with pytest.raises(ModelError, match="not fitted"):
        LstmAutoencoder(cfg.model, fast(), "a", context_k=2, device="cpu").score(ss[2], rows)
    with pytest.raises(ModelError, match="too few windows"):
        LstmAutoencoder(cfg.model, fast(), "a", context_k=500, device="cpu").fit(items_of(ss[:2]), items_of(ss[2:]))


def test_build_sequence_net_refuses_an_unknown_kind():
    with pytest.raises(ModelError, match="unknown"):
        build_sequence_net("other", {})


@pytest.mark.parametrize("cls", [LstmAutoencoder, CnnLstmAutoencoder])
def test_window_cycle_errors_average_to_the_score_and_point_to_the_window(sets, cls):
    cfg, ss = sets
    k = 3
    model = cls(cfg.model, fast(epochs=3), "a", context_k=k, seed=5, device="cpu").fit(items_of(ss[:2]), items_of(ss[2:]))
    rows = np.flatnonzero(normal_train_mask(ss[2]))
    err, win = model.window_cycle_errors(ss[2], rows)
    score = model.score(ss[2], rows)
    assert err.shape == (len(rows), k) and win.shape == (len(rows), k)
    have = np.isfinite(score)
    assert np.allclose(err[have].mean(axis=1), score[have], rtol=1e-5, atol=1e-9)
    assert np.isnan(err[~have]).all() and (win[~have] == -1).all()
    assert np.array_equal(win[have][:, -1], rows[have]) and (np.diff(win[have], axis=1) >= 1).all()  # the window ends at the row, cycles in time order
