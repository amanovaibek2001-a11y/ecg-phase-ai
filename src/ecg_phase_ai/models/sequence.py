"""Autoencoders of a sequence of K consecutive cycles: LSTM and CNN-LSTM (Phase 6, step 6.9, Exp. 4; TD-55).

A window is K cycles in a row (index step 1, no gap, every cycle with its ECG window and, for B and C, with phase features). The network sees
the whole window and redraws it; the anomaly score of the window is the mean squared error of the redrawing in the standardized space and is
given to the LAST cycle of the window. A cycle is therefore scored only from itself and from cycles that were already known, so the
window adds no waiting time to the detection (the cost of computing is measured in Exp. 7).
  * LSTM autoencoder: every cycle (the same numbers as in the Dense autoencoder) is embedded by a linear layer, an LSTM reads the K embeddings,
    its last state goes through a narrow latent layer, a second LSTM redraws the K cycles.
  * CNN-LSTM autoencoder: every cycle is compressed by the convolutional encoder of the Conv autoencoder, an LSTM reads the K codes, a narrow
    latent layer summarizes the window, a second LSTM gives K codes and the convolutional decoder redraws the cycles. Inputs A and C only.
With K = 1 the window is one cycle: this is the reference of Exp. 4. K is a parameter of the experiment, not of the configuration. Sizes are in
configs\\model.yaml and are fixed in advance, not tuned.
Training uses only windows in which ALL K cycles are clean normal cycles; early stopping uses the same kind of windows of the validation records.
Scoring returns NaN for a cycle that has no complete window (too close to a gap, an artifact or the start of the record): such cycles are not scored.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ecg_phase_ai.config import ModelConfig, TrainingConfig
from ecg_phase_ai.features import CycleSet, context_indices
from ecg_phase_ai.training import reconstruction_errors, resolve_device, train_autoencoder

from .autoencoder import ConvNet, _NeuralAutoencoder
from .base import ModelError, Standardizer, design_matrix, signal_columns, stack, usable_rows


class LstmNet(nn.Module):
    """Input and output: (n, K * d) rows (K cycles of d numbers, one after the other)."""

    def __init__(self, k: int, d: int, embed: int, hidden: int, latent: int) -> None:
        super().__init__()
        self.k, self.d = k, d
        self.embed = nn.Sequential(nn.Linear(d, embed), nn.ReLU())
        self.enc = nn.LSTM(embed, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU())
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = len(x)
        _, (h, _) = self.enc(self.embed(x.view(n, self.k, self.d)))
        z = self.from_latent(self.to_latent(h[-1])).unsqueeze(1).expand(-1, self.k, -1)
        y, _ = self.dec(z.contiguous())
        return self.out(y).reshape(n, self.k * self.d)


class CnnLstmNet(nn.Module):
    """Every cycle goes through the convolutional encoder and decoder of the Conv autoencoder; an LSTM works on the codes of the K cycles."""

    def __init__(self, k: int, window_n: int, side_n: int, channels: list[int], kernels: list[int], conv_latent: int, side_hidden: int,
                 hidden: int, latent: int) -> None:
        super().__init__()
        self.k, self.d = k, window_n + side_n
        self.cycle = ConvNet(window_n, side_n, channels, kernels, conv_latent, side_hidden)
        self.enc = nn.LSTM(conv_latent, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU())
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, conv_latent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = len(x)
        codes = self.cycle.encode(x.reshape(n * self.k, self.d)).view(n, self.k, -1)
        _, (h, _) = self.enc(codes)
        z = self.from_latent(self.to_latent(h[-1])).unsqueeze(1).expand(-1, self.k, -1)
        y, _ = self.dec(z.contiguous())
        return self.cycle.decode(self.out(y).reshape(n * self.k, -1)).view(n, self.k * self.d)


def build_sequence_net(kind: str, arch: dict) -> nn.Module:
    if kind == "lstm_ae":
        return LstmNet(arch["k"], arch["d"], arch["embed"], arch["hidden"], arch["latent"])
    if kind == "cnn_lstm_ae":
        return CnnLstmNet(arch["k"], arch["window_n"], arch["d"] - arch["window_n"], arch["channels"], arch["kernels"], arch["conv_latent"],
                          arch["side_hidden"], arch["hidden"], arch["latent"])
    raise ModelError(f"unknown sequence autoencoder {kind!r}")


class SequenceAutoencoder(_NeuralAutoencoder):
    """Common part of the LSTM and CNN-LSTM autoencoders: windows of K cycles, training, scoring of the last cycle of a window."""

    def __init__(self, model_config: ModelConfig, training_config: TrainingConfig, input_variant: str = "a", phase_variant: str = "v1", *,
                 context_k: int, seed: int = 42, device: str = "auto") -> None:
        if not isinstance(context_k, (int, np.integer)) or isinstance(context_k, bool) or context_k < 1:
            raise ModelError(f"context_k must be an integer of at least 1, got {context_k!r}")
        super().__init__(model_config, training_config, input_variant, phase_variant, seed=seed, device=device)
        self.context_k = int(context_k)
        self.n_windows = 0

    # -- windows
    def _cycles_to_windows(self, cs: CycleSet, idx: np.ndarray) -> np.ndarray:
        """Standardized float32 windows (m, K * d) of the row numbers `idx` (m, K)."""
        u, inverse = np.unique(idx, return_inverse=True)
        z = self.standardizer.transform(design_matrix(cs, u, self.input_variant, self.phase_variant)).astype(np.float32)
        return z[inverse.reshape(idx.shape)].reshape(len(idx), -1)

    def _windows_of_clean(self, items) -> np.ndarray:
        """Windows whose K cycles are ALL among the given rows of each cycle set."""
        out = []
        for cs, rows in items:
            mask = np.zeros(len(cs), dtype=bool)
            mask[np.asarray(rows, dtype=np.int64)] = True
            idx = context_indices(cs, self.context_k, mask)
            if len(idx):
                out.append(self._cycles_to_windows(cs, idx))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 0), dtype=np.float32)

    def _check_arch(self) -> None:
        raise NotImplementedError

    def _fit(self, items) -> None:
        first = items[0][0]
        for cs, rows in self._val_items:
            self._check_set(cs, first)
            if (~usable_rows(cs, self.input_variant, self.phase_variant)[rows]).any():
                raise ModelError(f"record {cs.record_id}: validation rows have no window or no phase features")
        self.standardizer = Standardizer(signal_columns(self.input_variant, self.window_n)).fit(stack(items, self.input_variant, self.phase_variant))
        xs, xv = self._windows_of_clean(items), self._windows_of_clean(self._val_items)
        if len(xs) < 2 or len(xv) < 1:
            raise ModelError(f"too few windows of {self.context_k} clean normal cycles in a row: {len(xs)} for training, {len(xv)} for validation")
        self.n_windows, self.n_val = int(len(xs)), int(len(xv))
        d = xs.shape[1] // self.context_k
        torch.manual_seed(self.seed)  # the same start weights for the same seed and architecture
        self.net, self.architecture = self._build(d)
        self.result = train_autoencoder(self.net, xs, xv, self.training_config, seed=self.seed, device=resolve_device(self.device_name))
        self.net.to("cpu")

    # -- scoring
    def complete_windows(self, cs: CycleSet) -> np.ndarray:
        """Row numbers (m, K) of every window of K linked cycles that the model can be applied to."""
        return context_indices(cs, self.context_k, usable_rows(cs, self.input_variant, self.phase_variant))

    def scorable(self, cs: CycleSet) -> np.ndarray:
        """Bool per cycle: the cycle is the last one of a complete window (K - 1 usable cycles before it, no gap)."""
        ok = np.zeros(len(cs), dtype=bool)
        idx = self.complete_windows(cs)
        if len(idx):
            ok[idx[:, -1]] = True
        return ok

    def _windows_ending_at(self, cs: CycleSet, rows) -> tuple[np.ndarray, np.ndarray]:
        """(row numbers (n, K) of the window that ends at each requested row, -1 where there is no complete window; bool n: has a window)."""
        if self.window_n is None:
            raise ModelError("the model is not fitted")
        rows = np.asarray(rows)
        self._check_set(cs, None)
        bad = ~usable_rows(cs, self.input_variant, self.phase_variant)[rows]
        if bad.any():
            raise ModelError(f"record {cs.record_id}: {int(bad.sum())} rows have no window or no phase features")
        win = np.full((len(rows), self.context_k), -1, dtype=np.int64)
        idx = self.complete_windows(cs)
        if len(idx):
            where = np.full(len(cs), -1, dtype=np.int64)
            where[idx[:, -1]] = np.arange(len(idx))
            w = where[rows]
            have = w >= 0
            win[have] = idx[w[have]]
            return win, have
        return win, np.zeros(len(rows), dtype=bool)

    def window_cycle_errors(self, cs: CycleSet, rows) -> tuple[np.ndarray, np.ndarray]:
        """(n, K) mean squared error of each of the K cycles of the window that ends at each row (NaN where there is no complete window), and the
        row numbers (n, K) of the window (-1 where none). The mean over K of the errors is the score of the window; this is the diagnostic view of the same numbers."""
        win, have = self._windows_ending_at(cs, rows)
        out = np.full(win.shape, np.nan)
        if have.any():
            x = torch.as_tensor(self._cycles_to_windows(cs, win[have]), dtype=torch.float32)
            self.net.eval()
            parts = []
            with torch.no_grad():
                for i in range(0, len(x), 4096):
                    b = x[i:i + 4096]
                    parts.append(((self.net(b) - b) ** 2).view(len(b), self.context_k, -1).mean(dim=2))
            out[have] = torch.cat(parts).numpy().astype(np.float64)
        return out, win

    def score(self, cs: CycleSet, rows) -> np.ndarray:
        """Score of the window that ends at each row; NaN where there is no complete window (the cycle is then not scored)."""
        win, have = self._windows_ending_at(cs, rows)
        out = np.full(len(win), np.nan)
        if have.any():
            x = torch.as_tensor(self._cycles_to_windows(cs, win[have]), dtype=torch.float32)
            out[have] = reconstruction_errors(self.net, x).numpy().astype(np.float64)
        if not np.isfinite(out[~np.isnan(out)]).all():
            raise ModelError("the model produced a score that is not a finite number")
        return out

    def _score(self, cs: CycleSet, rows: np.ndarray) -> np.ndarray:  # the public score() is overridden
        return self.score(cs, rows)

    def params(self) -> dict:
        return {**super().params(), "context_k": self.context_k, "n_windows": self.n_windows}

    def metadata(self) -> dict:
        return {**super().metadata(), "context_k": self.context_k}

    def extra_blob(self) -> dict:
        return {"context_k": self.context_k}


class LstmAutoencoder(SequenceAutoencoder):
    kind = "lstm_ae"

    def _build(self, d: int) -> tuple[nn.Module, dict]:
        c = self.model_config
        arch = {"k": self.context_k, "d": int(d), "embed": int(c.lstm_embed), "hidden": int(c.lstm_hidden), "latent": int(c.lstm_latent)}
        return build_sequence_net(self.kind, arch), arch


class CnnLstmAutoencoder(SequenceAutoencoder):
    """Inputs A and C (the input B has no ECG window to convolve)."""

    kind = "cnn_lstm_ae"

    def __init__(self, model_config: ModelConfig, training_config: TrainingConfig, input_variant: str = "a", phase_variant: str = "v1", **kw) -> None:
        if input_variant == "b":
            raise ModelError("the CNN-LSTM autoencoder needs the ECG window: use the input A or C")
        super().__init__(model_config, training_config, input_variant, phase_variant, **kw)

    def _build(self, d: int) -> tuple[nn.Module, dict]:
        c = self.model_config
        arch = {"k": self.context_k, "d": int(d), "window_n": int(self.window_n), "channels": [int(v) for v in c.conv_channels],
                "kernels": [int(v) for v in c.conv_kernels], "conv_latent": int(c.conv_latent), "side_hidden": int(c.conv_side_hidden),
                "hidden": int(c.lstm_hidden), "latent": int(c.lstm_latent)}
        return build_sequence_net(self.kind, arch), arch


SEQUENCE_KINDS = {"lstm_ae": LstmAutoencoder, "cnn_lstm_ae": CnnLstmAutoencoder}
