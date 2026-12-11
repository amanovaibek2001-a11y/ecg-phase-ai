"""Module 'training': training loop of the neural networks (see docs/ARCHITECTURE.md, section 3).

Status: loop with early stopping for autoencoders (Phase 5, step 5.3, TD-41). Importing it needs PyTorch.
"""

from .trainer import TrainingError, TrainingResult, reconstruction_errors, resolve_device, train_autoencoder

__all__ = ["TrainingError", "TrainingResult", "reconstruction_errors", "resolve_device", "train_autoencoder"]
