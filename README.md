# CIFAR-10 Image Classifier using CNN

A convolutional neural network (CNN) built with PyTorch that classifies images into 10 categories from the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html).

## Overview

This project implements a lightweight CNN for image classification, demonstrating core deep learning concepts including convolutional layers, data augmentation, early stopping, and evaluation metrics. The model is trained on the CIFAR-10 dataset, which consists of 60,000 32x32 color images across 10 classes.

### CIFAR-10 Classes

| Index | Class   | Index | Class  |
|-------|---------|-------|--------|
| 0     | plane   | 5     | dog    |
| 1     | car     | 6     | frog   |
| 2     | bird    | 7     | horse  |
| 3     | cat     | 8     | ship   |
| 4     | deer    | 9     | truck  |

## Architecture

The ConvNet architecture processes 32x32x3 input images through the following layers:

```
Input (3x32x32)
  |
Conv2d(3, 6, 5)  -->  ReLU  -->  MaxPool2d(2,2)    Output: 6x14x14
  |
Conv2d(6, 16, 5) -->  ReLU  -->  MaxPool2d(2,2)    Output: 16x5x5
  |
Flatten                                              Output: 400
  |
Linear(400, 120) -->  ReLU                           Output: 120
  |
Linear(120, 84)  -->  ReLU                           Output: 84
  |
Linear(84, 10)                                       Output: 10 (logits)
```

**Total parameters:** ~62,000

## Installation

```bash
# Clone the repository
git clone https://github.com/axe-hat/Image-Classifier-using-CNN.git
cd Image-Classifier-using-CNN

# Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Train the model

```bash
# Using the CLI entry point
python run.py train

# Using Make
make train

# Directly
cd src && python train.py
```

The CIFAR-10 dataset will be downloaded automatically on first run. Training uses:
- **Optimizer:** SGD with lr=0.001
- **Loss:** CrossEntropyLoss
- **Epochs:** 5 (with early stopping, patience=5)
- **Batch size:** 4
- **Data augmentation:** RandomHorizontalFlip, RandomCrop(32, padding=4), ColorJitter

### Evaluate a trained model

```bash
python run.py evaluate
python run.py evaluate --model path/to/checkpoint.pth

# Using Make
make evaluate
```

### Predict on a single image

```bash
python run.py predict path/to/image.png
python run.py predict path/to/image.jpg --model path/to/checkpoint.pth
```

### Clean up

```bash
make clean
```

## Project Structure

```
Image-Classifier-using-CNN/
├── Makefile              # Build targets (train, evaluate, clean)
├── README.md             # This file
├── requirements.txt      # Python dependencies
├── run.py                # CLI entry point (train/evaluate/predict)
└── src/
    ├── __init__.py       # Package marker
    ├── config.py         # Hyperparameters and constants
    ├── data.py           # Data loading with augmentation
    ├── evaluate.py       # Metrics (confusion matrix, P/R/F1)
    ├── model.py          # ConvNet architecture definition
    ├── predict.py        # Single-image prediction CLI
    ├── train.py          # Training loop with checkpointing
    └── utils.py          # Checkpoint save/load, EarlyStopping
```

## Sample Output

### Training

```
Epoch [1/5], Step [2000/12500], Loss: 2.2814
Epoch [1/5], Step [4000/12500], Loss: 2.1023
...
Epoch [1/5] avg loss: 1.9247
Checkpoint saved: ./cnn.pth (epoch 0, loss 1.9247)
...
Finished Training
```

### Evaluation

```
Overall Accuracy: 55.42%
=================================================================
Class         Accuracy   Precision    Recall        F1
-----------------------------------------------------------------
plane            61.20%     0.5893    0.6120    0.6004
car              66.50%     0.6512    0.6650    0.6580
bird             42.30%     0.4590    0.4230    0.4403
cat              35.80%     0.4103    0.3580    0.3824
deer             50.20%     0.5241    0.5020    0.5128
dog              49.10%     0.4687    0.4910    0.4796
frog             62.40%     0.6018    0.6240    0.6127
horse            60.90%     0.6324    0.6090    0.6205
ship             67.30%     0.6491    0.6730    0.6608
truck             58.50%     0.6082    0.5850    0.5964
-----------------------------------------------------------------
Macro Avg                    0.5594    0.5542    0.5564
```

### Prediction

```
Predicted class: cat
Confidence: 73.21%
```

## License

This project is provided for educational purposes.
