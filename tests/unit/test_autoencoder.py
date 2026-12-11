"""Phase 5, step 5.3: Dense autoencoder, training loop, configuration, storage."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ecg_phase_ai.config import ConfigError, ModelConfig, TrainingConfig, load_config  # noqa: E402
from ecg_phase_ai.features import build_cycle_set, normal_train_mask  # noqa: E402
from ecg_phase_ai.generator import generate_normal_ecg  # noqa: E402
from ecg_phase_ai.models import ModelError  # noqa: E402
from ecg_phase_ai.models.autoencoder import DenseAutoencoder, DenseNet, layer_sizes, load_autoencoder, save_autoencoder  # noqa: E402
from ecg_phase_ai.pipeline import extract_record_features  # noqa: E402
from ecg_phase_ai.training import TrainingError, resolve_device, train_autoencoder  # noqa: E402

FS = 360.0


@pytest.fixture(scope="module")
def sets():
    cfg = load_config()
    out = []
    for seed in (21, 22, 23):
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


def fast(cfg, **kw):
    return TrainingConfig(**{"epochs": 6, "batch_size": 64, "learning_rate": 1e-3, "patience": 3, **kw})


# ------------------------------------------------------------------ configuration
def test_model_and_training_config_defaults_and_limits():
    cfg = load_config()
    assert list(cfg.model.dense_hidden) == [128, 64] and cfg.model.dense_latent == 16
    assert (cfg.training.epochs, cfg.training.batch_size, cfg.training.patience) == (200, 256, 15)
    for bad in ({"dense_hidden": []}, {"dense_hidden": [32, 64]}, {"dense_hidden": [64, 1]}, {"dense_latent": 1}, {"dense_latent": 100}, {"dense_hidden": "x"}):
        with pytest.raises(ConfigError):
            ModelConfig(**bad)
    for bad in ({"epochs": 0}, {"batch_size": 1}, {"learning_rate": 0.0}, {"learning_rate": 2.0}, {"patience": 0}, {"min_delta": -1.0}, {"weight_decay": -0.1}):
        with pytest.raises(ConfigError):
            TrainingConfig(**bad)


def test_layer_sizes_keep_a_bottleneck_for_a_narrow_input():
    cfg = ModelConfig()
    assert layer_sizes(cfg, 254) == ([128, 64], 16)
    hidden, latent = layer_sizes(cfg, 16)  # input B
    assert hidden == [16, 16] and latent == 4
    assert layer_sizes(cfg, 4)[1] == 2


def test_dense_net_shapes():
    net = DenseNet(30, [16, 8], 4)
    assert net(torch.zeros(5, 30)).shape == (5, 30)
    assert net.encoder(torch.zeros(5, 30)).shape == (5, 4)


# ------------------------------------------------------------------ training
def test_training_lowers_the_error_and_restores_the_best_weights():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(8,))
    x = np.tile(base, (400, 1)) + 0.05 * rng.normal(size=(400, 8))
    net = DenseNet(8, [8], 2)
    res = train_autoencoder(net, x[:300], x[300:], TrainingConfig(epochs=40, batch_size=32, patience=40, min_delta=0.0), seed=1, device=torch.device("cpu"))
    assert res.history[-1]["train_loss"] < res.history[0]["train_loss"] * 0.5
    assert 1 <= res.best_epoch <= len(res.history)
    from ecg_phase_ai.training import reconstruction_errors

    now = float(reconstruction_errors(net, torch.as_tensor(x[300:], dtype=torch.float32)).mean())
    assert now == pytest.approx(res.best_val_loss, rel=1e-5)  # the weights of the best epoch are back


def test_early_stopping_stops_when_nothing_improves():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 6))
    net = DenseNet(6, [6], 2)
    res = train_autoencoder(net, x[:150], x[150:], TrainingConfig(epochs=100, batch_size=50, learning_rate=1e-9, patience=2, min_delta=1.0), seed=0,
                            device=torch.device("cpu"))
    assert res.stopped_early and len(res.history) == 3 and res.best_epoch == 1


def test_same_seed_gives_the_same_training_and_another_seed_does_not():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(120, 10))
    runs = []
    for seed in (5, 5, 6):
        torch.manual_seed(seed)
        net = DenseNet(10, [8], 3)
        res = train_autoencoder(net, x[:90], x[90:], TrainingConfig(epochs=5, batch_size=16, patience=10), seed=seed, device=torch.device("cpu"))
        runs.append([h["train_loss"] for h in res.history])
    assert runs[0] == runs[1] and runs[0] != runs[2]


def test_training_refuses_too_few_rows_and_a_non_finite_loss():
    net = DenseNet(4, [4], 2)
    with pytest.raises(TrainingError, match="too few rows"):
        train_autoencoder(net, np.zeros((1, 4)), np.zeros((3, 4)), TrainingConfig(), seed=0, device=torch.device("cpu"))
    with pytest.raises(TrainingError, match="not a finite"):
        train_autoencoder(net, np.full((10, 4), np.nan), np.zeros((3, 4)), TrainingConfig(epochs=2), seed=0, device=torch.device("cpu"))


def test_resolve_device():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cpu", "cuda")
    if not torch.cuda.is_available():
        with pytest.raises(TrainingError, match="no GPU"):
            resolve_device("cuda")


# ------------------------------------------------------------------ the model
@pytest.mark.parametrize("variant,pv", [("a", "v1"), ("b", "v2"), ("c", "v1")])
def test_autoencoder_scores_perturbed_cycles_higher(sets, variant, pv):
    cfg, ss = sets
    use = pv if variant != "a" else None
    model = DenseAutoencoder(cfg.model, fast(cfg, epochs=15), variant, pv, seed=3, device="cpu").fit(items_of(ss[:2], use), items_of(ss[2:], use))
    rows = np.flatnonzero(normal_train_mask(ss[2], use))
    clean = model.score(ss[2], rows)
    assert clean.shape == (len(rows),) and np.isfinite(clean).all() and (clean >= 0).all()
    saved = ss[2].segments.copy(), ss[2].rr_next.copy(), ss[2].values[pv][rows].copy()
    try:
        ss[2].segments[rows] = ss[2].segments[rows] * 3.0 + 1.0
        ss[2].rr_next[rows] = ss[2].rr_next[rows] * 2
        ss[2].values[pv][rows] = ss[2].values[pv][rows] * 5.0
        worse = model.score(ss[2], rows)
    finally:
        ss[2].segments[:], ss[2].rr_next[:], ss[2].values[pv][rows] = saved[0], saved[1], saved[2]
    assert np.median(worse) > np.median(clean)


def test_autoencoder_is_repeatable_and_reports_its_training(sets):
    cfg, ss = sets
    runs = [DenseAutoencoder(cfg.model, fast(cfg), "a", seed=9, device="cpu").fit(items_of(ss[:2]), items_of(ss[2:])) for _ in range(2)]
    rows = np.flatnonzero(normal_train_mask(ss[2]))
    assert np.array_equal(runs[0].score(ss[2], rows), runs[1].score(ss[2], rows))
    p = runs[0].params()
    assert p["architecture"] == {"n_inputs": 254, "hidden": [128, 64], "latent": 16} and p["n_parameters"] > 0
    assert 1 <= p["best_epoch"] <= p["epochs_run"] <= 6 and p["n_val"] == len(rows) and p["device"] == "cpu"
    assert runs[0].n_train == sum(len(r) for _, r in items_of(ss[:2])) and runs[0].metadata()["train_records"] == ["r21", "r22"]


def test_autoencoder_needs_validation_rows_and_a_matching_set(sets):
    cfg, ss = sets
    model = DenseAutoencoder(cfg.model, fast(cfg), "a", device="cpu")
    with pytest.raises(ModelError, match="early stopping needs"):
        model.fit(items_of(ss[:2]))
    with pytest.raises(ModelError, match="early stopping needs"):
        model.fit(items_of(ss[:2]), [(ss[2], np.array([], dtype=int))])
    with pytest.raises(ModelError, match="not fitted"):
        DenseAutoencoder(cfg.model, fast(cfg), "a", device="cpu").score(ss[2], np.arange(3))
    saved = ss[2].fs
    try:
        ss[2].fs = 250.0
        with pytest.raises(ModelError, match="expected 252 samples"):
            model.fit(items_of(ss[:2]), items_of(ss[2:]))
    finally:
        ss[2].fs = saved


def test_save_and_load_roundtrip(sets, tmp_path):
    import json

    cfg, ss = sets
    model = DenseAutoencoder(cfg.model, fast(cfg), "c", "v2", seed=4, device="cpu").fit(items_of(ss[:2], "v2"), items_of(ss[2:], "v2"))
    path = save_autoencoder(tmp_path / "m" / "dense_c_v2", model, config=cfg, extra={"branch": "synthetic"})
    assert path.suffix == ".pt" and path.with_suffix(".json").exists()
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["kind"] == "dense_ae" and meta["input_variant"] == "c" and meta["phase_variant"] == "v2" and meta["branch"] == "synthetic"
    assert meta["seed"] == 4 and meta["window_n"] == 252 and "torch" in meta and len(meta["history"]) == len(model.result.history)
    assert meta["params"]["training"]["batch_size"] == 64 and meta["model_config"]["dense_latent"] == 16
    back = load_autoencoder(tmp_path / "m" / "dense_c_v2", cfg.model, cfg.training)
    rows = np.flatnonzero(normal_train_mask(ss[2], "v2"))
    assert np.allclose(back.score(ss[2], rows), model.score(ss[2], rows), rtol=1e-6, atol=1e-9)


def test_load_refuses_other_torch_version_other_kind_and_missing_file(sets, tmp_path):
    cfg, ss = sets
    model = DenseAutoencoder(cfg.model, fast(cfg), "a", device="cpu").fit(items_of(ss[:2]), items_of(ss[2:]))
    save_autoencoder(tmp_path / "m", model, config=cfg)
    blob = torch.load(tmp_path / "m.pt", weights_only=True)
    torch.save({**blob, "torch": "1.0.0"}, tmp_path / "old.pt")
    (tmp_path / "old.json").write_text((tmp_path / "m.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ModelError, match="PyTorch"):
        load_autoencoder(tmp_path / "old", cfg.model, cfg.training)
    torch.save({**blob, "kind": "other"}, tmp_path / "other.pt")
    (tmp_path / "other.json").write_text((tmp_path / "m.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ModelError, match="not an autoencoder"):
        load_autoencoder(tmp_path / "other", cfg.model, cfg.training)
    with pytest.raises(ModelError, match="cannot read"):
        load_autoencoder(tmp_path / "nothing", cfg.model, cfg.training)


# ------------------------------------------------------------------ Conv autoencoder (step 5.4)
from ecg_phase_ai.models.autoencoder import ConvAutoencoder, ConvNet, build_conv  # noqa: E402


def test_conv_config_limits():
    cfg = ModelConfig()
    assert list(cfg.conv_channels) == [16, 32, 64] and list(cfg.conv_kernels) == [7, 7, 5] and cfg.conv_latent == 16
    for bad in ({"conv_channels": []}, {"conv_kernels": [7, 7]}, {"conv_kernels": [7, 6, 5]}, {"conv_kernels": [1, 7, 5]}, {"conv_latent": 1},
                {"conv_channels": [0, 4, 4]}, {"conv_side_hidden": 1}):
        with pytest.raises(ConfigError):
            ModelConfig(**bad)


@pytest.mark.parametrize("window_n,side_n", [(252, 2), (252, 16), (100, 4), (251, 2)])
def test_conv_net_reproduces_the_shape_of_the_input(window_n, side_n):
    net = ConvNet(window_n, side_n, [8, 16, 16], [7, 7, 5], 8, 8)
    x = torch.randn(5, window_n + side_n)
    assert net(x).shape == x.shape


@pytest.mark.parametrize("variant,pv", [("a", "v1"), ("c", "v2")])
def test_conv_autoencoder_scores_perturbed_cycles_higher_and_roundtrips(sets, tmp_path, variant, pv):
    cfg, ss = sets
    use = pv if variant != "a" else None
    model = ConvAutoencoder(cfg.model, fast(cfg, epochs=12), variant, pv, seed=3, device="cpu").fit(items_of(ss[:2], use), items_of(ss[2:], use))
    assert model.kind == "conv_ae" and model.architecture["window_n"] == 252 and model.architecture["n_inputs"] == (254 if variant == "a" else 268)
    rows = np.flatnonzero(normal_train_mask(ss[2], use))
    clean = model.score(ss[2], rows)
    assert clean.shape == (len(rows),) and np.isfinite(clean).all()
    saved = ss[2].segments.copy()
    try:
        ss[2].segments[rows] = ss[2].segments[rows] * 3.0 + 1.0
        worse = model.score(ss[2], rows)
    finally:
        ss[2].segments[:] = saved
    assert np.median(worse) > np.median(clean)
    save_autoencoder(tmp_path / f"conv_{variant}", model, config=cfg, extra={"branch": "synthetic"})
    back = load_autoencoder(tmp_path / f"conv_{variant}", cfg.model, cfg.training)
    assert isinstance(back, ConvAutoencoder) and back.architecture == model.architecture
    assert np.allclose(back.score(ss[2], rows), clean, rtol=1e-5, atol=1e-9)


def test_conv_autoencoder_is_repeatable(sets):
    cfg, ss = sets
    runs = [ConvAutoencoder(cfg.model, fast(cfg, epochs=4), "a", seed=9, device="cpu").fit(items_of(ss[:2]), items_of(ss[2:])) for _ in range(2)]
    rows = np.flatnonzero(normal_train_mask(ss[2]))
    assert np.array_equal(runs[0].score(ss[2], rows), runs[1].score(ss[2], rows))
    assert [h["train_loss"] for h in runs[0].result.history] == [h["train_loss"] for h in runs[1].result.history]


def test_conv_autoencoder_refuses_the_input_b(sets):
    cfg, _ = sets
    with pytest.raises(ModelError, match="needs the ECG window"):
        ConvAutoencoder(cfg.model, fast(cfg), "b", "v1")


def test_build_conv_from_architecture_matches_the_model(sets):
    cfg, ss = sets
    model = ConvAutoencoder(cfg.model, fast(cfg, epochs=2), "a", device="cpu").fit(items_of(ss[:2]), items_of(ss[2:]))
    assert sum(p.numel() for p in build_conv(model.architecture).parameters()) == model.params()["n_parameters"]
