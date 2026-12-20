"""Evaluation for the CIFAR-10 classifier: confusion matrix, accuracy, per-class precision, recall and F1."""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from calibration import calibration_report, fit_temperature
from config import CLASSES


def model_logits(model: nn.Module, images: torch.Tensor, tta: bool = False) -> torch.Tensor:
    """The model's logits for a batch. With test-time augmentation (tta) the logits of each image and of its
    mirror image are averaged: the model was trained with horizontal flips, so both views are equally valid."""
    logits = model(images)
    if tta:
        logits = (logits + model(torch.flip(images, dims=[3]))) / 2
    return logits


@torch.no_grad()
def collect_logits(model: nn.Module, data_loader: DataLoader, device: torch.device,
                   tta: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """(logits, labels) for a whole dataset, on the CPU."""
    model.eval()
    all_logits, all_labels = [], []
    for images, labels in data_loader:
        all_logits.append(model_logits(model, images.to(device), tta).float().cpu())
        all_labels.append(torch.as_tensor(labels))
    if not all_logits:
        raise ValueError('the data loader is empty')
    return torch.cat(all_logits), torch.cat(all_labels).long()


def confusion_from_logits(logits: torch.Tensor, labels: torch.Tensor, num_classes: int = 10) -> np.ndarray:
    """Confusion matrix: entry [i][j] counts images of true class i predicted as class j."""
    predicted = logits.argmax(dim=1).numpy()
    truth = labels.numpy()
    return np.bincount(truth * num_classes + predicted,
                       minlength=num_classes * num_classes).reshape(num_classes, num_classes).astype(np.int64)


def compute_confusion_matrix(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
    tta: bool = False,
) -> np.ndarray:
    """Confusion matrix over a dataset: entry [i][j] counts images of true class i predicted as class j."""
    logits, labels = collect_logits(model, data_loader, device, tta)
    return confusion_from_logits(logits, labels, num_classes)


def per_class_accuracy(confusion_matrix: np.ndarray) -> List[float]:
    """Per-class accuracy (recall), in percent."""
    totals = confusion_matrix.sum(axis=1)
    return [100.0 * confusion_matrix[i, i] / t if t else 0.0 for i, t in enumerate(totals)]


def precision_recall_f1(confusion_matrix: np.ndarray) -> Tuple[List[float], List[float], List[float]]:
    """Per-class precision, recall and F1 (0 where undefined)."""
    tp = np.diag(confusion_matrix).astype(float)
    predicted = confusion_matrix.sum(axis=0)
    actual = confusion_matrix.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return precision.tolist(), recall.tolist(), f1.tolist()


def overall_accuracy(confusion_matrix: np.ndarray) -> float:
    """Overall accuracy, in percent."""
    total = confusion_matrix.sum()
    return 100.0 * np.trace(confusion_matrix) / total if total else 0.0


def summarize(confusion_matrix: np.ndarray, classes: Sequence[str] = CLASSES) -> Dict:
    """Every metric, as plain numbers (e.g. to save as JSON)."""
    precision, recall, f1 = precision_recall_f1(confusion_matrix)
    return {
        'accuracy': overall_accuracy(confusion_matrix),
        'macro_precision': float(np.mean(precision)),
        'macro_recall': float(np.mean(recall)),
        'macro_f1': float(np.mean(f1)),
        'per_class': {name: {'accuracy': acc, 'precision': p, 'recall': r, 'f1': f}
                      for name, acc, p, r, f in zip(classes, per_class_accuracy(confusion_matrix), precision,
                                                     recall, f1, strict=True)},
        'confusion_matrix': confusion_matrix.tolist(),
    }


def format_metrics(summary: Dict) -> str:
    """The summary as a table."""
    lines = [f"Overall accuracy: {summary['accuracy']:.2f}%", '=' * 58,
             f"{'Class':<10} {'Accuracy':>10} {'Precision':>11} {'Recall':>9} {'F1':>9}", '-' * 58]
    for name, m in summary['per_class'].items():
        lines.append(f"{name:<10} {m['accuracy']:>9.2f}% {m['precision']:>11.4f} {m['recall']:>9.4f} {m['f1']:>9.4f}")
    lines += ['-' * 58, f"{'Macro avg':<10} {'':>10} {summary['macro_precision']:>11.4f} "
                        f"{summary['macro_recall']:>9.4f} {summary['macro_f1']:>9.4f}"]
    calibration = summary.get('calibration')
    if calibration:
        lines += ['', f"{'Confidence':<26} {'ECE':>8} {'NLL':>8} {'Mean conf.':>11}"]
        for name, c in calibration.items():
            label = f"{name} (T={c['temperature']:.3f})"
            lines.append(f"{label:<26} {c['ece']:>7.2f}% {c['nll']:>8.4f} {c['mean_confidence']:>10.2f}%")
    return '\n'.join(lines)


def assess(model: nn.Module, data_loader: DataLoader, device: torch.device, tta: bool = False,
           temperature: Optional[float] = None) -> Dict:
    """Every metric for a model on a dataset: the summary above, plus how well its confidences are calibrated
    (ECE, NLL), before and, given a temperature, after temperature scaling."""
    logits, labels = collect_logits(model, data_loader, device, tta)
    summary = summarize(confusion_from_logits(logits, labels, len(CLASSES)))
    summary['tta'] = tta
    summary['calibration'] = {'uncalibrated': calibration_report(logits, labels, 1.0)}
    if temperature is not None:
        summary['calibration']['calibrated'] = calibration_report(logits, labels, temperature)
    return summary


def fit_temperatures(model: nn.Module, val_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """Temperatures fitted on the validation split, one for plain predictions and one for flip TTA (averaging two
    views changes how confident the logits are, so each mode gets its own)."""
    return {mode: fit_temperature(*collect_logits(model, val_loader, device, tta=mode == 'tta'))
            for mode in ('plain', 'tta')}


def print_metrics(model: nn.Module, data_loader: DataLoader, device: torch.device) -> Dict:
    """Evaluate the model, print the metrics table and return the summary."""
    summary = summarize(compute_confusion_matrix(model, data_loader, device))
    print('\n' + format_metrics(summary) + '\n')
    return summary


def plot_confusion_matrix(confusion_matrix: np.ndarray, path: str, classes: Sequence[str] = CLASSES,
                          title: Optional[str] = None) -> None:
    """Save the confusion matrix as an image (row-normalized, so each row shows where a class's images went)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = confusion_matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(confusion_matrix, rows, out=np.zeros(confusion_matrix.shape), where=rows > 0)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha='right')
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title or 'Confusion matrix (share of each true class)')
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f'{normalized[i, j]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if normalized[i, j] > 0.5 else 'black')
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
