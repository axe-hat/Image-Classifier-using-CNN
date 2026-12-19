import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from evaluate import collect_logits, compute_confusion_matrix, model_logits
from model import build_model
from predict import load_model, predict_topk
from predict import main as predict_main
from utils import save_checkpoint


class Asymmetric(nn.Module):
    """Logit 0 is the mean of the left half of the image, logit 1 of the right half."""

    def forward(self, x):
        left, right = x[..., :16].mean(dim=(1, 2, 3)), x[..., 16:].mean(dim=(1, 2, 3))
        return torch.stack([left, right] + [torch.zeros_like(left)] * 8, dim=1)


def test_tta_averages_the_image_and_its_mirror():
    x = torch.zeros(1, 3, 32, 32)
    x[..., :16] = 1.0                                    # bright left half
    plain, tta = model_logits(Asymmetric(), x), model_logits(Asymmetric(), x, tta=True)
    assert plain[0, 0] == 1.0 and plain[0, 1] == 0.0
    assert tta[0, 0] == pytest.approx(0.5) and tta[0, 1] == pytest.approx(0.5)


def test_logits_are_collected_for_the_whole_loader_in_order():
    loader = [(torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 2, 3])), (torch.randn(2, 3, 32, 32), [4, 5])]
    logits, labels = collect_logits(build_model('lenet'), loader, torch.device('cpu'), tta=True)
    assert logits.shape == (6, 10) and labels.tolist() == [0, 1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        collect_logits(build_model('lenet'), [], torch.device('cpu'))


def test_the_confusion_matrix_with_tta_counts_every_image_once():
    loader = [(torch.randn(5, 3, 32, 32), torch.tensor([0, 1, 2, 3, 4]))]
    cm = compute_confusion_matrix(build_model('lenet'), loader, torch.device('cpu'), tta=True)
    assert cm.shape == (10, 10) and cm.sum() == 5 and cm[:5].sum() == 5


@pytest.fixture
def checkpoint(tmp_path):
    path = str(tmp_path / 'model.pth')
    save_checkpoint(build_model('cifarnet'), None, 1, 0.5, path, arch='cifarnet')
    return path


def test_tta_predictions_are_ranked_probabilities(checkpoint, tmp_path):
    image = tmp_path / 'x.png'
    Image.fromarray((np.random.default_rng(1).random((40, 40, 3)) * 255).astype('uint8')).save(image)
    ranked = predict_topk(str(image), load_model(checkpoint, torch.device('cpu')), torch.device('cpu'), k=10, tta=True)
    confidences = [c for _, c in ranked]
    assert confidences == sorted(confidences, reverse=True) and sum(confidences) == pytest.approx(100.0, abs=1e-3)
    assert predict_main([str(image), '--model', checkpoint, '--tta', '--top-k', '1']) == 0


def test_top_k_must_be_at_least_one(checkpoint, tmp_path):
    with pytest.raises(SystemExit):
        predict_main([str(tmp_path / 'x.png'), '--model', checkpoint, '--top-k', '0'])
