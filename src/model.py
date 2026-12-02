"""CNN architectures for CIFAR-10 classification."""

from typing import Dict, List, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNet(nn.Module):
    """The original small LeNet-style CNN, kept as a baseline (about 62k parameters).

    Conv(3,6,5) -> ReLU -> MaxPool -> Conv(6,16,5) -> ReLU -> MaxPool -> FC 120 -> FC 84 -> FC 10
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def conv_bn(in_channels: int, out_channels: int) -> nn.Sequential:
    """3x3 convolution, batch norm, ReLU (padding keeps the spatial size)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class CifarNet(nn.Module):
    """A VGG-style CNN for 32x32 images: three stages of two 3x3 conv-BN-ReLU blocks, each followed by
    max pooling and dropout, then global average pooling and a linear classifier.

    Input 3x32x32 -> 64x16x16 -> 128x8x8 -> 256x4x4 -> global average pool -> 256 -> 10 logits.
    """

    STAGES: List[int] = [64, 128, 256]

    def __init__(self, num_classes: int = 10, dropout: float = 0.2) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        channels = 3
        for width in self.STAGES:
            layers += [conv_bn(channels, width), conv_bn(width, width), nn.MaxPool2d(2), nn.Dropout(dropout)]
            channels = width
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(self.pool(x), 1)
        return self.classifier(x)


ARCHITECTURES: Dict[str, Type[nn.Module]] = {'cifarnet': CifarNet, 'lenet': ConvNet}


def build_model(arch: str = 'cifarnet', num_classes: int = 10) -> Union[CifarNet, ConvNet]:
    """Create a model by name: 'cifarnet' (default) or 'lenet'."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from: {', '.join(ARCHITECTURES)}")
    return ARCHITECTURES[arch](num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
