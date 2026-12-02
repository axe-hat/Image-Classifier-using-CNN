"""Utility functions for model checkpointing and early stopping."""

import os
from typing import Optional, Tuple

import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    filepath: str,
) -> None:
    """Save a training checkpoint.

    Args:
        model: PyTorch model to save.
        optimizer: Optimizer state to save.
        epoch: Current epoch number.
        loss: Current loss value.
        filepath: Path to save the checkpoint file.
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
    torch.save(checkpoint, filepath)
    print(f'Checkpoint saved: {filepath} (epoch {epoch}, loss {loss:.4f})')


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[int, float]:
    """Load a training checkpoint.

    Args:
        filepath: Path to the checkpoint file.
        model: PyTorch model to load weights into.
        optimizer: Optional optimizer to restore state.

    Returns:
        Tuple of (epoch, loss) from the checkpoint.

    Raises:
        FileNotFoundError: If checkpoint file does not exist.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f'No checkpoint found at {filepath}')

    # map_location: a checkpoint saved on a GPU must still load on a CPU-only machine
    checkpoint = torch.load(filepath, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch: int = checkpoint['epoch']
    loss: float = checkpoint['loss']
    print(f'Checkpoint loaded: {filepath} (epoch {epoch}, loss {loss:.4f})')
    return epoch, loss


class EarlyStopping:
    """Stop training when validation loss stops improving.

    Args:
        patience: Number of epochs to wait for improvement before stopping.
        min_delta: Minimum change to qualify as an improvement.
        verbose: Whether to print messages on improvement/stopping.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        verbose: bool = True,
    ) -> None:
        self.patience: int = patience
        self.min_delta: float = min_delta
        self.verbose: bool = verbose
        self.counter: int = 0
        self.best_loss: Optional[float] = None
        self.should_stop: bool = False

    def __call__(self, val_loss: float) -> bool:
        """Check if training should stop.

        Args:
            val_loss: Current validation loss.

        Returns:
            True if training should stop, False otherwise.
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.verbose:
                print(f'EarlyStopping: val_loss improved to {val_loss:.4f}')
        else:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping: no improvement '
                      f'({self.counter}/{self.patience})')
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop
