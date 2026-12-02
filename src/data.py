"""Data loading and augmentation for CIFAR-10, with a held-out validation split."""

from typing import List, Optional, Tuple

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, Subset

from config import BATCH_SIZE, DATA_ROOT, IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD, TrainConfig


def get_train_transforms() -> transforms.Compose:
    """Training transforms with augmentation: random crop with 4px padding, horizontal flip, slight colour
    jitter, then normalization with CIFAR-10's channel statistics."""
    return transforms.Compose([
        transforms.RandomCrop(IMAGE_SIZE, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def get_test_transforms() -> transforms.Compose:
    """Validation, test and prediction transforms: normalization only."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def split_indices(n: int, val_size: int, seed: int) -> Tuple[List[int], List[int]]:
    """Shuffle 0..n-1 with a fixed seed and split it into (train, validation) index lists."""
    if not 0 <= val_size < n:
        raise ValueError(f'val_size must be between 0 and {n - 1}, got {val_size}')
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return order[val_size:], order[:val_size]


def _dataset(name: str, root: str, train: bool, transform: transforms.Compose) -> Dataset:
    if name == 'cifar10':
        return torchvision.datasets.CIFAR10(root=root, train=train, download=True, transform=transform)
    if name == 'fake':          # random images in CIFAR's shape: smoke tests and CI, no download
        return torchvision.datasets.FakeData(size=1000 if train else 200, image_size=(3, IMAGE_SIZE, IMAGE_SIZE),
                                             num_classes=10, transform=transform, random_offset=0 if train else 1)
    raise ValueError(f"Unknown dataset '{name}'. Choose 'cifar10' or 'fake'.")


def _loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)


def get_loaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """(train, validation, test) loaders. The validation images are held out of the training set and are
    seen without augmentation; the test set is used only for the final evaluation."""
    train_full = _dataset(cfg.dataset, cfg.data_root, True, get_train_transforms())
    val_full = _dataset(cfg.dataset, cfg.data_root, True, get_test_transforms())
    n = len(train_full)
    val_size = min(cfg.val_size, n // 10) if cfg.dataset == 'fake' else cfg.val_size
    train_idx, val_idx = split_indices(n, val_size, cfg.seed)
    if cfg.limit:
        train_idx = train_idx[:cfg.limit]
        val_idx = val_idx[:max(1, cfg.limit // 10)]
    test = _dataset(cfg.dataset, cfg.data_root, False, get_test_transforms())
    return (_loader(Subset(train_full, train_idx), cfg.batch_size, True, cfg.num_workers),
            _loader(Subset(val_full, val_idx), cfg.batch_size, False, cfg.num_workers),
            _loader(test, cfg.batch_size, False, cfg.num_workers))


def get_test_loader(batch_size: Optional[int] = None, dataset: str = 'cifar10', data_root: str = DATA_ROOT,
                    num_workers: int = 2) -> DataLoader:
    """The test set alone (for evaluation)."""
    return _loader(_dataset(dataset, data_root, False, get_test_transforms()), batch_size or BATCH_SIZE, False,
                   num_workers)
