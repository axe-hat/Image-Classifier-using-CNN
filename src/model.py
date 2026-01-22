"""ConvNet model definition for CIFAR-10 classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNet(nn.Module):
    """A simple CNN for CIFAR-10 image classification.

    Architecture:
        - Conv2d(3, 6, 5) -> ReLU -> MaxPool2d(2, 2)
        - Conv2d(6, 16, 5) -> ReLU -> MaxPool2d(2, 2)
        - Linear(16*5*5, 120) -> ReLU
        - Linear(120, 84) -> ReLU
        - Linear(84, 10)
    """

    def __init__(self) -> None:
        super(ConvNet, self).__init__()
        self.conv1: nn.Conv2d = nn.Conv2d(3, 6, 5)
        self.pool: nn.MaxPool2d = nn.MaxPool2d(2, 2)
        self.conv2: nn.Conv2d = nn.Conv2d(6, 16, 5)
        self.fc1: nn.Linear = nn.Linear(16 * 5 * 5, 120)
        self.fc2: nn.Linear = nn.Linear(120, 84)
        self.fc3: nn.Linear = nn.Linear(84, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
