"""Hyperparameters and configuration constants for CIFAR-10 CNN training."""

from typing import Tuple

# Training hyperparameters
NUM_EPOCHS: int = 5
BATCH_SIZE: int = 4
LEARNING_RATE: float = 0.001

# CIFAR-10 class names
CLASSES: Tuple[str, ...] = (
    'plane', 'car', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
)

# Normalization parameters (per-channel mean and std)
NORMALIZE_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
NORMALIZE_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)

# Data directory
DATA_ROOT: str = './data'

# Model save path
MODEL_PATH: str = './cnn.pth'
