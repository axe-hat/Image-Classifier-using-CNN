"""Evaluation utilities for CIFAR-10 CNN classifier.

Provides confusion matrix computation, per-class accuracy,
precision/recall/F1 calculation, and a summary printer.
"""

from typing import List, Tuple

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

from config import CLASSES


def compute_confusion_matrix(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
) -> np.ndarray:
    """Compute the confusion matrix over a dataset.

    Args:
        model: Trained PyTorch model.
        data_loader: DataLoader for evaluation data.
        device: torch.device to run inference on.
        num_classes: Number of output classes.

    Returns:
        numpy.ndarray of shape (num_classes, num_classes) where
        entry [i][j] is the count of true class i predicted as class j.
    """
    confusion: np.ndarray = np.zeros((num_classes, num_classes), dtype=int)
    model.eval()

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            for t, p in zip(labels.cpu().numpy(), predicted.cpu().numpy()):
                confusion[t][p] += 1

    return confusion


def per_class_accuracy(confusion_matrix: np.ndarray) -> List[float]:
    """Compute per-class accuracy from a confusion matrix.

    Args:
        confusion_matrix: numpy.ndarray of shape (num_classes, num_classes).

    Returns:
        List of per-class accuracy percentages.
    """
    accuracies: List[float] = []
    for i in range(len(confusion_matrix)):
        total: int = confusion_matrix[i].sum()
        correct: int = confusion_matrix[i][i]
        acc: float = 100.0 * correct / total if total > 0 else 0.0
        accuracies.append(acc)
    return accuracies


def precision_recall_f1(
    confusion_matrix: np.ndarray,
) -> Tuple[List[float], List[float], List[float]]:
    """Compute per-class precision, recall, and F1 score.

    Args:
        confusion_matrix: numpy.ndarray of shape (num_classes, num_classes).

    Returns:
        Tuple of (precisions, recalls, f1_scores), each a list of floats.
    """
    num_classes: int = len(confusion_matrix)
    precisions: List[float] = []
    recalls: List[float] = []
    f1_scores: List[float] = []

    for i in range(num_classes):
        tp: int = confusion_matrix[i][i]
        fp: int = confusion_matrix[:, i].sum() - tp
        fn: int = confusion_matrix[i, :].sum() - tp

        precision: float = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall: float = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1: float = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return precisions, recalls, f1_scores


def overall_accuracy(confusion_matrix: np.ndarray) -> float:
    """Compute overall accuracy from a confusion matrix.

    Args:
        confusion_matrix: numpy.ndarray of shape (num_classes, num_classes).

    Returns:
        Overall accuracy as a percentage.
    """
    correct: int = np.trace(confusion_matrix)
    total: int = confusion_matrix.sum()
    return 100.0 * correct / total if total > 0 else 0.0


def print_metrics(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> None:
    """Evaluate model and print a full metrics summary.

    Prints overall accuracy, per-class accuracy, and per-class
    precision/recall/F1 in a formatted table.

    Args:
        model: Trained PyTorch model.
        data_loader: DataLoader for evaluation data.
        device: torch.device to run inference on.
    """
    cm: np.ndarray = compute_confusion_matrix(model, data_loader, device)
    acc: float = overall_accuracy(cm)
    class_acc: List[float] = per_class_accuracy(cm)
    prec, rec, f1 = precision_recall_f1(cm)

    print(f'\nOverall Accuracy: {acc:.2f}%')
    print(f'{"":=<65}')
    print(f'{"Class":<12} {"Accuracy":>10} {"Precision":>11} '
          f'{"Recall":>9} {"F1":>9}')
    print(f'{"":-<65}')

    for i, cls_name in enumerate(CLASSES):
        print(f'{cls_name:<12} {class_acc[i]:>9.2f}% {prec[i]:>10.4f} '
              f'{rec[i]:>9.4f} {f1[i]:>9.4f}')

    print(f'{"":-<65}')

    # Macro averages
    macro_prec: float = np.mean(prec)
    macro_rec: float = np.mean(rec)
    macro_f1: float = np.mean(f1)
    print(f'{"Macro Avg":<12} {"":>10} {macro_prec:>10.4f} '
          f'{macro_rec:>9.4f} {macro_f1:>9.4f}')
    print()
