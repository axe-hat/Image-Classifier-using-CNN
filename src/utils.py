"""Checkpointing, early stopping, seeding and device selection."""

import os
import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int) -> None:
    """Make runs repeatable (same split, same initial weights, same shuffling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_device(name: Optional[str] = None) -> torch.device:
    """The device to use: the one named, else CUDA, then Apple MPS, then CPU."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    loss: float,
    filepath: str,
    **extra: Any,
) -> None:
    """Save a training checkpoint. `extra` (e.g. arch, classes, val_accuracy, config) is stored with it, so a
    checkpoint says which model it belongs to."""
    checkpoint: Dict[str, Any] = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict() if optimizer is not None else None,
        'loss': loss,
        **extra,
    }
    os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
    torch.save(checkpoint, filepath)


def read_checkpoint(filepath: str) -> Dict[str, Any]:
    """The checkpoint as a dict. A checkpoint trained on a GPU loads on a CPU-only machine too. A file holding
    only a state_dict (the older format) is returned as {'model_state_dict': ...}."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f'No checkpoint found at {filepath}')
    checkpoint = torch.load(filepath, map_location='cpu', weights_only=True)
    if 'model_state_dict' not in checkpoint:
        checkpoint = {'model_state_dict': checkpoint}
    return checkpoint


def update_checkpoint(filepath: str, **extra: Any) -> None:
    """Add or replace metadata (e.g. a fitted temperature) in a saved checkpoint, keeping everything else."""
    checkpoint = read_checkpoint(filepath)
    checkpoint.update(extra)
    torch.save(checkpoint, filepath)


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[int, float]:
    """Load weights (and the optimizer state, if given) and return (epoch, loss)."""
    checkpoint = read_checkpoint(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None and checkpoint.get('optimizer_state_dict'):
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint.get('epoch', -1), checkpoint.get('loss', float('nan'))


class EarlyStopping:
    """Stop training when the validation loss stops improving.

    Args:
        patience: Epochs to wait for an improvement before stopping.
        min_delta: How much lower the loss must be to count as an improvement.
        verbose: Print a line when the patience runs out.
    """

    def __init__(self, patience: int = 5, min_delta: float = 0.0, verbose: bool = True) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss: Optional[float] = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        """Record this epoch's validation loss; True when training should stop."""
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                if self.verbose:
                    print(f'Early stopping: no better validation loss for {self.patience} epochs')
        return self.should_stop
