"""Training script for CIFAR-10 CNN classifier."""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

from model import ConvNet
from data import get_train_loader, get_test_loader
from evaluate import print_metrics
from utils import save_checkpoint, EarlyStopping
from config import (
    NUM_EPOCHS, LEARNING_RATE,
    MODEL_PATH
)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def imshow(img):
    """Unnormalize and display an image."""
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()


def train():
    """Run the full training pipeline."""
    # Create data loaders (with augmentation for training)
    train_loader = get_train_loader()
    test_loader = get_test_loader()

    # Initialize model, loss, and optimizer
    model = ConvNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)

    # Training with early stopping and best-model checkpointing
    early_stopping = EarlyStopping(patience=5, min_delta=0.01)
    best_loss = float('inf')
    n_total_steps = len(train_loader)

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0

        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if (i + 1) % 2000 == 0:
                print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], '
                      f'Step [{i+1}/{n_total_steps}], '
                      f'Loss: {loss.item():.4f}')

        avg_loss = epoch_loss / n_total_steps
        print(f'Epoch [{epoch+1}/{NUM_EPOCHS}] avg loss: {avg_loss:.4f}')

        # Save best model checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(model, optimizer, epoch, avg_loss, MODEL_PATH)

        # Check early stopping
        if early_stopping(avg_loss):
            print(f'Early stopping triggered at epoch {epoch+1}')
            break

    print('Finished Training')

    # Evaluate the model with full metrics
    print_metrics(model, test_loader, device)


if __name__ == '__main__':
    train()
