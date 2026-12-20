import numpy as np
import pytest
import torch
import torch.nn as nn

from evaluate import (
    compute_confusion_matrix,
    format_metrics,
    overall_accuracy,
    per_class_accuracy,
    plot_confusion_matrix,
    precision_recall_f1,
    summarize,
)

# 3 classes: rows are the true class, columns the predicted one
CM = np.array([[5, 1, 0],
               [2, 3, 1],
               [0, 0, 4]])


def test_accuracy_counts_the_diagonal():
    assert overall_accuracy(CM) == pytest.approx(100 * 12 / 16)
    assert per_class_accuracy(CM) == pytest.approx([100 * 5 / 6, 100 * 3 / 6, 100.0])


def test_precision_recall_and_f1_per_class():
    precision, recall, f1 = precision_recall_f1(CM)
    assert precision == pytest.approx([5 / 7, 3 / 4, 4 / 5])
    assert recall == pytest.approx([5 / 6, 3 / 6, 4 / 4])
    assert f1[1] == pytest.approx(2 * (3 / 4) * (3 / 6) / ((3 / 4) + (3 / 6)))


def test_a_class_never_predicted_or_never_seen_scores_zero_instead_of_failing():
    cm = np.array([[3, 0], [0, 0]])
    precision, recall, f1 = precision_recall_f1(cm)
    assert (precision[1], recall[1], f1[1]) == (0.0, 0.0, 0.0)
    assert per_class_accuracy(cm)[1] == 0.0


class Fixed(nn.Module):
    """Always predicts class 1."""

    def forward(self, x):
        out = torch.zeros(x.shape[0], 10)
        out[:, 1] = 1.0
        return out


def test_the_confusion_matrix_from_a_model_and_loader():
    loader = [(torch.zeros(4, 3, 32, 32), torch.tensor([0, 1, 1, 9]))]
    cm = compute_confusion_matrix(Fixed(), loader, torch.device('cpu'))
    assert cm.sum() == 4 and cm[0, 1] == 1 and cm[1, 1] == 2 and cm[9, 1] == 1


def test_the_summary_table_and_plot(tmp_path):
    cm = np.eye(10, dtype=int) * 3
    summary = summarize(cm)
    assert summary['accuracy'] == 100.0 and summary['macro_f1'] == pytest.approx(1.0)
    assert 'Overall accuracy: 100.00%' in format_metrics(summary)
    plot_confusion_matrix(cm, str(tmp_path / 'cm.png'))
    assert (tmp_path / 'cm.png').stat().st_size > 0
