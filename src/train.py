"""Training script for CIFAR-10 CNN classifier."""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

from model import ConvNet
from data import get_train_loader, get_test_loader
from evaluate import print_metrics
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

    # Train the model
    n_total_steps = len(train_loader)
    for epoch in range(NUM_EPOCHS):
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

            if (i + 1) % 2000 == 0:
                print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], '
                      f'Step [{i+1}/{n_total_steps}], '
                      f'Loss: {loss.item():.4f}')

    print('Finished Training')

    # Save the trained model
    torch.save(model.state_dict(), MODEL_PATH)
    print(f'Model saved to {MODEL_PATH}')

    # Evaluate the model with full metrics
    print_metrics(model, test_loader, device)


if __name__ == '__main__':
    train()
