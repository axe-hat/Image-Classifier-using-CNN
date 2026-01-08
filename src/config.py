"""Hyperparameters and configuration constants for CIFAR-10 CNN training."""

# Training hyperparameters
NUM_EPOCHS = 5
BATCH_SIZE = 4
LEARNING_RATE = 0.001

# CIFAR-10 class names
CLASSES = (
    'plane', 'car', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
)

# Normalization parameters (per-channel mean and std)
NORMALIZE_MEAN = (0.5, 0.5, 0.5)
NORMALIZE_STD = (0.5, 0.5, 0.5)

# Data directory
DATA_ROOT = './data'

# Model save path
MODEL_PATH = './cnn.pth'
