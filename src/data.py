"""Data loading and augmentation for CIFAR-10."""

from typing import Optional

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from config import BATCH_SIZE, NORMALIZE_MEAN, NORMALIZE_STD, DATA_ROOT


def get_train_transforms() -> transforms.Compose:
    """Return training transforms with data augmentation.

    Augmentations applied:
        - RandomHorizontalFlip: 50% chance of horizontal flip
        - RandomCrop(32, padding=4): random crop with 4px padding
        - ColorJitter: slight brightness, contrast, and saturation variation
        - Normalize: per-channel normalization to [-1, 1]
    """
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomCrop(32, padding=4),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def get_test_transforms() -> transforms.Compose:
    """Return test transforms (no augmentation, just normalize)."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def get_train_loader(batch_size: Optional[int] = None) -> DataLoader:
    """Create a DataLoader for the CIFAR-10 training set.

    Args:
        batch_size: Override default batch size from config.

    Returns:
        DataLoader for training data with augmentation.
    """
    bs: int = batch_size if batch_size is not None else BATCH_SIZE
    train_dataset = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=True,
        transform=get_train_transforms()
    )
    return DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=2)


def get_test_loader(batch_size: Optional[int] = None) -> DataLoader:
    """Create a DataLoader for the CIFAR-10 test set.

    Args:
        batch_size: Override default batch size from config.

    Returns:
        DataLoader for test data without augmentation.
    """
    bs: int = batch_size if batch_size is not None else BATCH_SIZE
    test_dataset = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=False, download=True,
        transform=get_test_transforms()
    )
    return DataLoader(test_dataset, batch_size=bs, shuffle=False, num_workers=2)
