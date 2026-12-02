# CIFAR-10 Image Classifier using CNN

[![CI](https://github.com/axe-hat/Image-Classifier-using-CNN/actions/workflows/ci.yml/badge.svg)](https://github.com/axe-hat/Image-Classifier-using-CNN/actions/workflows/ci.yml)

A convolutional neural network in PyTorch that sorts small photos into the 10 classes of
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): plane, car, bird, cat, deer, dog, frog, horse, ship, truck.
It trains with a proper validation split, keeps the best checkpoint, reports per-class metrics with a confusion
matrix, and predicts the class of any image from the command line.

## Results

Measured on the 10,000 CIFAR-10 test images, with the checkpoint that had the best validation accuracy, after
**8 epochs on a CPU** (16 cores, about 20 minutes; `python run.py train --epochs 8`):

| Model | Parameters | Epochs | Test accuracy | Macro F1 |
|---|---|---|---|---|
| CifarNet (default) | 1.15M | 8 | **85.15%** | 0.850 |

| Class | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| plane | 86.8% | 0.854 | 0.868 | 0.861 |
| car | 94.0% | 0.932 | 0.940 | 0.936 |
| bird | 77.8% | 0.816 | 0.778 | 0.797 |
| cat | 64.8% | 0.767 | 0.648 | 0.702 |
| deer | 85.9% | 0.821 | 0.859 | 0.840 |
| dog | 79.7% | 0.762 | 0.797 | 0.779 |
| frog | 91.5% | 0.847 | 0.915 | 0.880 |
| horse | 87.5% | 0.888 | 0.875 | 0.882 |
| ship | 91.4% | 0.919 | 0.914 | 0.916 |
| truck | 92.1% | 0.899 | 0.921 | 0.910 |

Validation accuracy was still rising at epoch 8 (80.2%, 84.2%, 86.5% over the last three), so longer runs should
score higher; the default is 30 epochs. Results for longer runs will be added here as they are measured.

## How it works

**Data.** The 50,000 CIFAR-10 training images are split once, with a fixed seed, into 45,000 for training and
5,000 for validation. Training images are augmented (random crop with 4 px padding, horizontal flip, slight colour
jitter); validation and test images are only normalized with CIFAR-10's channel statistics. The 10,000 test images
are used once, at the end, on the best checkpoint.

**Model** (`--arch cifarnet`, the default, about 1.15M parameters). Three stages of two 3x3 conv, batch-norm, ReLU
blocks, each followed by max pooling and dropout, then global average pooling and one linear layer:

```
Input 3x32x32
  [conv-BN-ReLU 64]  x2  -> max pool -> dropout     64x16x16
  [conv-BN-ReLU 128] x2  -> max pool -> dropout     128x8x8
  [conv-BN-ReLU 256] x2  -> max pool -> dropout     256x4x4
  global average pool                               256
  linear                                            10 logits
```

The original small LeNet-style network (about 62k parameters) is still there as a baseline: `--arch lenet`.

**Training.** SGD with Nesterov momentum and weight decay, a one-cycle learning-rate schedule, cross-entropy with
label smoothing, mixed precision on a CUDA GPU. After every epoch the model is measured on the validation split;
the checkpoint with the best validation accuracy is kept, and training stops early when the validation loss has not
improved for 8 epochs. Runs are repeatable (`--seed`).

## Install

```bash
git clone https://github.com/axe-hat/Image-Classifier-using-CNN.git
cd Image-Classifier-using-CNN
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # CPU only? pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu first
```

Python 3.10 or newer. A GPU is used automatically when there is one (CUDA, or Apple MPS); otherwise the CPU.

## Use

```bash
python run.py train                          # downloads CIFAR-10 (170 MB) on first run, trains the default CNN
python run.py train --epochs 50 --lr 0.05    # any setting can be changed: python run.py train --help
python run.py train --arch lenet --output checkpoints/lenet.pth      # the small baseline

python run.py evaluate --plot confusion.png  # test-set metrics for checkpoints/cnn.pth, and the confusion matrix
python run.py predict cat.jpg dog.png        # top-3 classes for each image (any size; resized to 32x32)
```

Training writes, next to the checkpoint (`checkpoints/cnn.pth` by default): `cnn.metrics.json` (test-set accuracy and
per-class precision, recall, F1), `cnn.history.json` (loss, accuracy and learning rate per epoch) and
`cnn.confusion.png`.

`make help` lists the same as Make targets (`make train`, `make evaluate`, `make test`, `make smoke`, `make clean`).

## Tests

```bash
pip install pytest
python -m pytest -q
python run.py train --dataset fake --epochs 1 --limit 256 --workers 0 --output checkpoints/smoke.pth   # smoke run, no download
```

The tests cover the model shapes, the metric calculations, early stopping, checkpoints (including the weights-only
files saved by earlier versions), the validation split, prediction, and a short real training run on random images.
GitHub Actions runs them on Python 3.10 and 3.12.

## Project structure

```
Image-Classifier-using-CNN/
|-- run.py                 command line: train, evaluate, predict
|-- Makefile               the same as make targets
|-- requirements.txt
|-- src/
|   |-- config.py          settings (TrainConfig), class names, normalization
|   |-- data.py            CIFAR-10 loading, augmentation, validation split
|   |-- model.py           CifarNet (default) and the LeNet-style baseline
|   |-- train.py           training loop, checkpointing, early stopping, final test
|   |-- evaluate.py        confusion matrix, accuracy, precision, recall, F1, plot
|   |-- predict.py         predict images with a checkpoint
|   `-- utils.py           checkpoints, early stopping, seeding, device choice
|-- tests/                 pytest
`-- .github/workflows/     CI
```
