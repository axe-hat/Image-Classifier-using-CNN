# CIFAR-10 Image Classifier using CNN

[![CI](https://github.com/axe-hat/Image-Classifier-using-CNN/actions/workflows/ci.yml/badge.svg)](https://github.com/axe-hat/Image-Classifier-using-CNN/actions/workflows/ci.yml)

A convolutional neural network in PyTorch that sorts small photos into the 10 classes of
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): plane, car, bird, cat, deer, dog, frog, horse, ship, truck.
It trains with a proper validation split, keeps the best checkpoint, reports per-class metrics with a confusion
matrix, calibrates its confidences, and predicts the class of any image from the command line.

## Results

Measured on the 10,000 CIFAR-10 test images, with the checkpoint that had the best validation accuracy, after
**8 epochs on a CPU** (16 cores, about 20 minutes; `python run.py train --epochs 8`):

| Model | Parameters | Epochs | Test accuracy | Macro F1 |
|---|---|---|---|---|
| CifarNet (default) | 1.15M | 8 | **85.15%** | 0.850 |
| CifarNet + flip test-time augmentation (`--tta`) | 1.15M | 8 | **85.67%** | 0.856 |

Confidences, same checkpoint and test images (`python run.py evaluate`, after `python run.py calibrate`). The
temperature is fitted on the 5,000 validation images, never on the test set:

| Confidences | Temperature | ECE (lower is better) | NLL | Mean confidence |
|---|---|---|---|---|
| raw network output | 1.000 | 6.72% | 0.474 | 78.5% |
| calibrated | 0.716 | **1.22%** | **0.440** | 86.0% |
| calibrated, with `--tta` | 0.712 | **1.10%** | **0.427** | 86.2% |

The raw network is under-confident: it is right 85% of the time but says 78.5% on average, which is what label
smoothing does. After calibration a "90%" prediction is right about 90% of the time.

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

**Test-time augmentation** (`--tta`, for `evaluate` and `predict`). The model also looks at the mirror image of each
photo and the two sets of logits are averaged. It was trained with horizontal flips, so both views are equally
valid; on the test set this adds about half a point of accuracy for twice the inference time.

**Calibration.** At the end of training (or with `python run.py calibrate` for an older checkpoint) one number,
the temperature T, is fitted on the validation split by minimizing the negative log-likelihood of
`softmax(logits / T)` (temperature scaling, Guo et al. 2017). It is stored in the checkpoint, one for plain and one
for `--tta` predictions, and `predict` uses it for the confidences it prints; `--uncalibrated` shows the raw ones.
Scaling never changes which class is predicted, only how sure the model says it is. Calibration is measured with
the expected calibration error (ECE): predictions are grouped by confidence and the gap between confidence and
accuracy is averaged.

**Training.** SGD with Nesterov momentum and weight decay, a one-cycle learning-rate schedule, cross-entropy with
label smoothing, mixed precision on a CUDA GPU. After every epoch the model is measured on the validation split;
the checkpoint with the best validation accuracy is kept, and training stops early when the validation loss has not
improved for 8 epochs. Runs are repeatable (`--seed`). Finally the temperatures are fitted and the best
checkpoint is measured once on the test set, with and without `--tta`.

## Install

```bash
git clone https://github.com/axe-hat/Image-Classifier-using-CNN.git
cd Image-Classifier-using-CNN
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # CPU only? pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu first
```

Python 3.11 or newer (tested on 3.11, 3.13 and 3.14). A GPU is used automatically when there is one (CUDA, or Apple MPS); otherwise the CPU.

## Use

```bash
python run.py train                          # downloads CIFAR-10 (170 MB) on first run, trains the default CNN
python run.py train --epochs 50 --lr 0.05    # any setting can be changed: python run.py train --help
python run.py train --arch lenet --output checkpoints/lenet.pth      # the small baseline

python run.py evaluate --plot confusion.png  # test-set metrics for checkpoints/cnn.pth, and the confusion matrix
python run.py evaluate --tta                 # the same with flip test-time augmentation
python run.py calibrate                      # fit the temperatures for a checkpoint trained before calibration existed
python run.py predict cat.jpg dog.png        # top-3 classes for each image (any size; resized to 32x32)
python run.py predict cat.jpg --tta --top-k 5
```

Training writes, next to the checkpoint (`checkpoints/cnn.pth` by default): `cnn.metrics.json` (test-set accuracy,
per-class precision, recall, F1, calibration before and after, and the same with `--tta`), `cnn.history.json`
(loss, accuracy and learning rate per epoch) and `cnn.confusion.png`.

`make help` lists the same as Make targets (`make train`, `make evaluate`, `make calibrate`, `make test`,
`make test-real`, `make lint`, `make smoke`, `make clean`).

## Tests

```bash
pip install pytest
python -m pytest -q
CNN_REAL_E2E=1 python -m pytest -q tests/test_e2e_cli.py    # also checks a trained checkpoint on real CIFAR-10
python run.py train --dataset fake --epochs 1 --limit 256 --workers 0 --output checkpoints/smoke.pth   # smoke run, no download
```

The tests cover the model shapes, the metric calculations, early stopping, checkpoints (including the weights-only
files saved by earlier versions), the validation split, prediction, and a short real training run on random images.
Calibration is checked against logits with a known distortion (the fitted temperature must recover it), along with
the ECE on hand-made cases and flip TTA on a model that sees left and right differently. `tests/test_e2e_cli.py`
drives the command line as a user does: `train`, `evaluate --tta`, `calibrate` and `predict` on random images and,
with `CNN_REAL_E2E=1`, on the real test set with `checkpoints/cnn.pth` (TTA must not lose accuracy and calibration
must lower the ECE). GitHub Actions runs ruff and the tests on Python 3.11, 3.13 and 3.14.

## Project structure

```
Image-Classifier-using-CNN/
|-- run.py                 command line: train, evaluate, predict
|-- Makefile               the same as make targets
|-- requirements.txt
|-- pyproject.toml         ruff and pytest settings
|-- src/
|   |-- config.py          settings (TrainConfig), class names, normalization
|   |-- data.py            CIFAR-10 loading, augmentation, validation split
|   |-- model.py           CifarNet (default) and the LeNet-style baseline
|   |-- train.py           training loop, checkpointing, early stopping, final test
|   |-- evaluate.py        logits (with optional flip TTA), confusion matrix, metrics, plot
|   |-- calibration.py     temperature scaling, expected calibration error
|   |-- predict.py         predict images with a checkpoint (calibrated confidences)
|   `-- utils.py           checkpoints, early stopping, seeding, device choice
|-- tests/                 pytest
`-- .github/workflows/     CI
```
