"""Hyperparameters and configuration for CIFAR-10 CNN training."""

from dataclasses import asdict, dataclass
from typing import Optional, Tuple

# CIFAR-10 class names, in label order
CLASSES: Tuple[str, ...] = (
    'plane', 'car', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
)

# Per-channel mean and std of the CIFAR-10 training images
NORMALIZE_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
NORMALIZE_STD: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)

IMAGE_SIZE: int = 32
DATA_ROOT: str = './data'
MODEL_PATH: str = './checkpoints/cnn.pth'


@dataclass
class TrainConfig:
    """Everything a training run needs; every field can be set from `run.py train`."""

    arch: str = 'cifarnet'            # 'cifarnet' (default) or 'lenet' (the original small baseline)
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.1                   # peak learning rate of the one-cycle schedule
    momentum: float = 0.9
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1
    val_size: int = 5000              # images held out of the training set for validation
    patience: int = 8                 # early stopping: epochs without a better validation loss
    seed: int = 42
    num_workers: int = 2
    dataset: str = 'cifar10'          # 'cifar10', or 'fake' for quick smoke runs without a download
    limit: Optional[int] = None       # use only this many training images (quick runs)
    data_root: str = DATA_ROOT
    output: str = MODEL_PATH
    device: Optional[str] = None      # None: cuda, then mps, then cpu

    def to_dict(self) -> dict:
        return asdict(self)


# Kept for scripts written against the earlier module-level constants
NUM_EPOCHS: int = TrainConfig.epochs
BATCH_SIZE: int = TrainConfig.batch_size
LEARNING_RATE: float = TrainConfig.lr
