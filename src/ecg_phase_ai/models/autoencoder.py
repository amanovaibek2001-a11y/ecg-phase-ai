"""Autoencoders: Dense (Phase 5, step 5.3, TD-41) and 1D Conv (step 5.4, TD-42).

A neural network learns to redraw the normal cycles of the training records through a narrow latent layer; the anomaly score is
the mean squared error of the redrawing in the standardized space (the same score as the PCA baseline, so the two are comparable).
The score is a number of the model, not a probability of a disease (SRS 9.6). Input A, B or C is the design matrix of step 5.2.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ecg_phase_ai.config import AppConfig, ModelConfig, TrainingConfig
from ecg_phase_ai.features import CycleSet
from ecg_phase_ai.training import TrainingResult, reconstruction_errors, resolve_device, train_autoencoder

from .metadata import common_metadata
from .base import AnomalyModel, Items, ModelError, Standardizer, design_matrix, signal_columns, stack, usable_rows


def layer_sizes(config: ModelConfig, n_inputs: int) -> tuple[list[int], int]:
    """Hidden widths and latent size for an input of `n_inputs` numbers: no layer is wider than the input, the latent layer is at most a quarter of it."""
    hidden = [min(int(w), n_inputs) for w in config.dense_hidden]
    latent = max(2, min(config.dense_latent, n_inputs // 4, min(hidden)))
    return hidden, latent


class DenseNet(nn.Module):
    def __init__(self, n_inputs: int, hidden: list[int], latent: int) -> None:
        super().__init__()
        enc, previous = [], n_inputs
        for width in hidden:
            enc += [nn.Linear(previous, width), nn.ReLU()]
            previous = width
        enc.append(nn.Linear(previous, latent))
        dec, previous = [], latent
        for width in reversed(hidden):
            dec += [nn.Linear(previous, width), nn.ReLU()]
            previous = width
        dec.append(nn.Linear(previous, n_inputs))
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ConvNet(nn.Module):
    """Convolutions over the ECG window (the first `window_n` columns of the design matrix); the remaining columns (RR, and for the input C the
    phase features and masks) go through a small side branch; both meet in the latent layer. The output has the same columns as the input."""

    def __init__(self, window_n: int, side_n: int, channels: list[int], kernels: list[int], latent: int, side_hidden: int) -> None:
        super().__init__()
        self.window_n, self.side_n = window_n, side_n
        enc, lengths, c_in = [], [window_n], 1
        for c, k in zip(channels, kernels):
            enc += [nn.Conv1d(c_in, c, k, stride=2, padding=k // 2), nn.ReLU()]
            lengths.append((lengths[-1] + 2 * (k // 2) - k) // 2 + 1)
            c_in = c
        self.conv = nn.Sequential(*enc)
        self.last_channels, self.last_length = channels[-1], lengths[-1]
        flat = self.last_channels * self.last_length
        self.side_enc = nn.Sequential(nn.Linear(side_n, side_hidden), nn.ReLU())
        self.to_latent = nn.Linear(flat + side_hidden, latent)
        self.from_latent = nn.Sequential(nn.Linear(latent, flat), nn.ReLU())
        self.side_dec = nn.Sequential(nn.Linear(latent, side_hidden), nn.ReLU(), nn.Linear(side_hidden, side_n))
        dec = []
        for i in reversed(range(len(channels))):
            k = kernels[i]
            pad = k // 2
            out_pad = lengths[i] - ((lengths[i + 1] - 1) * 2 - 2 * pad + k)
            if not 0 <= out_pad < 2:
                raise ModelError(f"the window of {window_n} samples does not fit the convolution of layer {i + 1}")
            dec += [nn.ConvTranspose1d(channels[i], channels[i - 1] if i > 0 else 1, k, stride=2, padding=pad, output_padding=out_pad)]
            if i > 0:
                dec.append(nn.ReLU())
        self.deconv = nn.Sequential(*dec)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        window, side = x[:, :self.window_n].unsqueeze(1), x[:, self.window_n:]
        return self.to_latent(torch.cat([self.conv(window).flatten(1), self.side_enc(side)], dim=1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        d = self.from_latent(z).view(len(z), self.last_channels, self.last_length)
        return torch.cat([self.deconv(d).squeeze(1), self.side_dec(z)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class _NeuralAutoencoder(AnomalyModel):
    """Common part: training with early stopping, scoring, parameters. Subclasses build the network (`_build`)."""

    kind = "autoencoder"

    def __init__(self, model_config: ModelConfig, training_config: TrainingConfig, input_variant: str = "a", phase_variant: str = "v1", *,
                 seed: int = 42, device: str = "auto") -> None:
        super().__init__(input_variant, phase_variant, seed=seed)
        self.model_config, self.training_config, self.device_name = model_config, training_config, device
        self.standardizer: Standardizer | None = None
        self.net: nn.Module | None = None
        self.result: TrainingResult | None = None
        self.architecture: dict | None = None
        self._val_items: Items | None = None

    def _build(self, n_inputs: int) -> tuple[nn.Module, dict]:
        raise NotImplementedError

    def fit(self, items: Items, val_items: Items | None = None) -> _NeuralAutoencoder:
        """`items`: the clean normal cycles of the training records; `val_items`: the clean normal cycles of the validation records (early stopping)."""
        val_items = [(cs, np.asarray(rows)) for cs, rows in (val_items or []) if len(rows)]
        if not val_items:
            raise ModelError("early stopping needs the clean normal cycles of the validation records (val_items)")
        self._val_items = val_items
        try:
            return super().fit(items)  # type: ignore[return-value]
        finally:
            self._val_items = None

    def _fit(self, items: Items) -> None:
        first = items[0][0]
        for cs, rows in self._val_items:
            self._check_set(cs, first)
            if (~usable_rows(cs, self.input_variant, self.phase_variant)[rows]).any():
                raise ModelError(f"record {cs.record_id}: validation rows have no window or no phase features")
        x = stack(items, self.input_variant, self.phase_variant)
        xv = stack(self._val_items, self.input_variant, self.phase_variant)
        self.standardizer = Standardizer(signal_columns(self.input_variant, self.window_n)).fit(x)
        torch.manual_seed(self.seed)  # the same start weights for the same seed and architecture
        self.net, self.architecture = self._build(int(x.shape[1]))
        device = resolve_device(self.device_name)
        self.result = train_autoencoder(self.net, self.standardizer.transform(x), self.standardizer.transform(xv), self.training_config,
                                        seed=self.seed, device=device)
        self.net.to("cpu")
        self.n_val = int(len(xv))

    def _score(self, cs: CycleSet, rows: np.ndarray) -> np.ndarray:
        z = self.standardizer.transform(design_matrix(cs, rows, self.input_variant, self.phase_variant))
        return reconstruction_errors(self.net, torch.as_tensor(z, dtype=torch.float32)).numpy().astype(np.float64)

    def extra_blob(self) -> dict:
        """Additional entries of the saved file (the sequence autoencoders store their context length)."""
        return {}

    def params(self) -> dict:
        r = self.result
        return {"architecture": self.architecture, "n_parameters": int(sum(p.numel() for p in self.net.parameters())) if self.net else None,
                "training": asdict(self.training_config), "device": r.device if r else None,
                "epochs_run": len(r.history) if r else None, "best_epoch": r.best_epoch if r else None,
                "best_val_loss": r.best_val_loss if r else None, "stopped_early": r.stopped_early if r else None,
                "train_seconds": r.seconds if r else None, "n_val": getattr(self, "n_val", None)}




class DenseAutoencoder(_NeuralAutoencoder):
    kind = "dense_ae"

    def _build(self, n_inputs: int) -> tuple[nn.Module, dict]:
        hidden, latent = layer_sizes(self.model_config, n_inputs)
        return DenseNet(n_inputs, hidden, latent), {"n_inputs": n_inputs, "hidden": hidden, "latent": latent}


class ConvAutoencoder(_NeuralAutoencoder):
    """1D Conv autoencoder for the inputs A and C (the input B has no ECG window to convolve)."""

    kind = "conv_ae"

    def __init__(self, model_config: ModelConfig, training_config: TrainingConfig, input_variant: str = "a", phase_variant: str = "v1", **kw) -> None:
        if input_variant == "b":
            raise ModelError("the Conv autoencoder needs the ECG window: use the input A or C (the input B belongs to the Dense autoencoder)")
        super().__init__(model_config, training_config, input_variant, phase_variant, **kw)

    def _build(self, n_inputs: int) -> tuple[nn.Module, dict]:
        c = self.model_config
        arch = {"n_inputs": n_inputs, "window_n": int(self.window_n), "channels": [int(v) for v in c.conv_channels],
                "kernels": [int(v) for v in c.conv_kernels], "latent": int(c.conv_latent), "side_hidden": int(c.conv_side_hidden)}
        return build_conv(arch), arch


def build_conv(arch: dict) -> ConvNet:
    return ConvNet(arch["window_n"], arch["n_inputs"] - arch["window_n"], arch["channels"], arch["kernels"], arch["latent"], arch["side_hidden"])


# ------------------------------------------------------------------ storage
def save_autoencoder(stem, model: _NeuralAutoencoder, *, config: AppConfig, extra: dict | None = None) -> Path:
    """`<stem>.pt` (weights, scaling, architecture) + `<stem>.json` (metadata, history of the training, library versions)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    meta = {**common_metadata(model, config, stem, extra), "torch": str(torch.__version__), "model_config": asdict(model.model_config),
            "history": model.result.history}
    torch.save({"kind": model.kind, "state_dict": model.net.state_dict(), "architecture": model.architecture,
                "mean": torch.as_tensor(model.standardizer.mean), "scale": torch.as_tensor(model.standardizer.scale),
                "input_variant": model.input_variant, "phase_variant": model.phase_variant, "window_n": model.window_n, "fs": model.fs,
                "seed": model.seed, "torch": str(torch.__version__), **model.extra_blob()}, stem.with_suffix(".pt"))
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return stem.with_suffix(".pt")


def load_autoencoder(stem, model_config: ModelConfig, training_config: TrainingConfig) -> _NeuralAutoencoder:
    """Load a Dense or Conv autoencoder for scoring. A file of another PyTorch major version is refused (SRS 27.4)."""
    stem = Path(stem)
    try:
        blob = torch.load(stem.with_suffix(".pt"), map_location="cpu", weights_only=True)
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RuntimeError) as exc:
        raise ModelError(f"cannot read the model {stem}: {exc}") from exc
    from .sequence import SEQUENCE_KINDS, build_sequence_net  # the sequence models (step 6.9) import this module

    kinds = {"dense_ae": DenseAutoencoder, "conv_ae": ConvAutoencoder, **SEQUENCE_KINDS}
    if blob.get("kind") not in kinds:
        raise ModelError(f"{stem.with_suffix('.pt')} is not an autoencoder of this project")
    if str(blob.get("torch", "")).split(".")[0] != torch.__version__.split(".")[0]:
        raise ModelError(f"the model was saved with PyTorch {blob.get('torch')}, this is {torch.__version__}: train it again")
    arch = blob["architecture"]
    sequence = blob["kind"] in SEQUENCE_KINDS
    model = kinds[blob["kind"]](model_config, training_config, blob["input_variant"], blob["phase_variant"], seed=blob["seed"],
                                **({"context_k": int(blob["context_k"])} if sequence else {}))
    if sequence:
        model.net = build_sequence_net(blob["kind"], arch)
    else:
        model.net = build_conv(arch) if blob["kind"] == "conv_ae" else DenseNet(arch["n_inputs"], list(arch["hidden"]), arch["latent"])
    model.net.load_state_dict(blob["state_dict"])
    model.net.eval()
    model.architecture = arch
    model.standardizer = Standardizer(signal_columns(model.input_variant, blob["window_n"]))
    model.standardizer.mean, model.standardizer.scale = blob["mean"].numpy(), blob["scale"].numpy()
    model.window_n, model.fs = blob["window_n"], blob["fs"]
    model.n_train, model.train_records = meta.get("n_train", 0), list(meta.get("train_records", []))
    model.result = TrainingResult(history=list(meta.get("history", [])), best_epoch=meta.get("params", {}).get("best_epoch") or 0,
                                  best_val_loss=meta.get("params", {}).get("best_val_loss") or float("nan"),
                                  stopped_early=bool(meta.get("params", {}).get("stopped_early")), device="cpu")
    return model
