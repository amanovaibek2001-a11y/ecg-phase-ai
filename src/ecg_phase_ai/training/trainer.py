"""Training loop of the autoencoders (Phase 5, step 5.3, TD-41; SRS 9.5).

One loop for all architectures: mini-batches of the normal training cycles, Adam, early stopping on the reconstruction error of the
normal validation cycles, the best weights are restored, the history of every epoch is kept. The order of the batches comes from a
generator seeded with `seed`, so the same data, seed and device give the same numbers (on the CPU; a GPU may differ in the last digits).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from ecg_phase_ai.config import TrainingConfig


class TrainingError(RuntimeError):
    """The training cannot start or the loss is not a finite number."""


@dataclass
class TrainingResult:
    history: list[dict] = field(default_factory=list)  # per epoch: epoch, train_loss, val_loss, seconds
    best_epoch: int = 0  # 1-based
    best_val_loss: float = float("nan")
    stopped_early: bool = False
    seconds: float = 0.0
    device: str = "cpu"


def resolve_device(name: str) -> torch.device:
    """`auto` takes the GPU when there is one, `cuda` requires it, `cpu` is always possible (SRS 2.2: the GPU is optional)."""
    if name == "cuda" and not torch.cuda.is_available():
        raise TrainingError("device 'cuda' was asked for, but PyTorch sees no GPU")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


@torch.no_grad()
def reconstruction_errors(net: nn.Module, x: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Mean squared error of every row (the anomaly score of an autoencoder)."""
    net.eval()
    out = [((net(x[i:i + chunk]) - x[i:i + chunk]) ** 2).mean(dim=1) for i in range(0, len(x), chunk)]
    return torch.cat(out) if out else x.new_zeros(0)


def train_autoencoder(net: nn.Module, x_train: np.ndarray, x_val: np.ndarray, config: TrainingConfig, *, seed: int, device: torch.device) -> TrainingResult:
    """Train `net` in place on the standardized rows `x_train`; the weights of the best epoch on `x_val` are restored at the end."""
    if len(x_train) < 2 or len(x_val) < 1:
        raise TrainingError(f"too few rows: {len(x_train)} for training and {len(x_val)} for validation")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net.to(device)
    xt = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    xv = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    result = TrainingResult(device=str(device))
    best_state, best_val, since_best = None, float("inf"), 0
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        order = torch.randperm(len(xt), generator=generator).to(device)
        total = 0.0
        for i in range(0, len(xt), config.batch_size):
            batch = xt[order[i:i + config.batch_size]]
            loss = ((net(batch) - batch) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        train_loss = total / len(xt)
        val_loss = float(reconstruction_errors(net, xv).mean())
        if not (np.isfinite(train_loss) and np.isfinite(val_loss)):
            raise TrainingError(f"the loss is not a finite number in epoch {epoch} (train {train_loss}, validation {val_loss})")
        result.history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "seconds": time.perf_counter() - t0})
        if val_loss < best_val - config.min_delta:
            best_val, since_best = val_loss, 0
            result.best_epoch, result.best_val_loss = epoch, val_loss
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
        else:
            since_best += 1
            if since_best >= config.patience:
                result.stopped_early = True
                break
    if best_state is None:  # the validation error never decreased by min_delta: keep the weights of the last epoch
        result.best_epoch, result.best_val_loss = len(result.history), result.history[-1]["val_loss"]
    else:
        net.load_state_dict(best_state)
    result.seconds = time.perf_counter() - started
    return result
