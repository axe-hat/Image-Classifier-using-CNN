import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from calibration import calibration_report, expected_calibration_error, fit_temperature, negative_log_likelihood
from evaluate import assess, collect_logits, compute_confusion_matrix, fit_temperatures, format_metrics, model_logits
from model import build_model
from predict import load_classifier, predict_topk, temperature_for
from predict import main as predict_main
from utils import read_checkpoint, save_checkpoint, update_checkpoint


def sampled(n=20000, classes=10, seed=0):
    """Logits and labels drawn from softmax(logits): labels that are calibrated for these logits at T=1."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, classes, generator=g) * 2.0
    labels = torch.multinomial(torch.softmax(logits, dim=1), 1, generator=g).squeeze(1)
    return logits, labels


@pytest.mark.parametrize('true_temperature', [0.5, 1.0, 2.5])
def test_the_fitted_temperature_recovers_the_one_the_logits_were_distorted_by(true_temperature):
    logits, labels = sampled()
    # the network reports logits * (1/T): over-confident for T > 1, under-confident for T < 1
    fitted = fit_temperature(logits / true_temperature, labels)
    assert fitted == pytest.approx(1 / true_temperature, rel=0.08)


def test_scaling_lowers_the_nll_and_the_ece_of_distorted_logits():
    logits, labels = sampled()
    overconfident = logits * 3
    t = fit_temperature(overconfident, labels)
    before, after = calibration_report(overconfident, labels), calibration_report(overconfident, labels, t)
    assert after['nll'] < before['nll'] and after['ece'] < before['ece'] / 3
    assert negative_log_likelihood(overconfident, labels, t) == pytest.approx(after['nll'])


def test_a_temperature_never_changes_which_class_is_predicted():
    logits, _ = sampled(n=500)
    for t in (0.3, 1.0, 4.0):
        assert torch.equal((logits / t).argmax(dim=1), logits.argmax(dim=1))


def test_ece_is_zero_when_confidence_matches_accuracy_and_large_when_it_does_not():
    # every prediction 75% sure and right 3 times in 4
    probs = torch.tensor([[0.75, 0.25]] * 4)
    assert expected_calibration_error(probs, torch.tensor([0, 0, 0, 1])) == pytest.approx(0.0, abs=1e-5)
    # certain and always wrong
    assert expected_calibration_error(torch.tensor([[1.0, 0.0]] * 3), torch.tensor([1, 1, 1])) == pytest.approx(100.0)
    assert expected_calibration_error(torch.empty(0, 2), torch.empty(0, dtype=torch.long)) == 0.0


def test_fit_temperature_refuses_mismatched_or_empty_inputs():
    with pytest.raises(ValueError):
        fit_temperature(torch.zeros(3, 10), torch.zeros(2, dtype=torch.long))
    with pytest.raises(ValueError):
        fit_temperature(torch.zeros(0, 10), torch.zeros(0, dtype=torch.long))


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


def test_assess_reports_accuracy_and_calibration_before_and_after():
    torch.manual_seed(0)
    loader = [(torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,)))]
    model = build_model('lenet')
    temperatures = fit_temperatures(model, loader, torch.device('cpu'))
    assert set(temperatures) == {'plain', 'tta'} and all(t > 0 for t in temperatures.values())
    summary = assess(model, loader, torch.device('cpu'), tta=True, temperature=temperatures['tta'])
    assert summary['tta'] is True and set(summary['calibration']) == {'uncalibrated', 'calibrated'}
    assert sum(map(sum, summary['confusion_matrix'])) == 16
    text = format_metrics(summary)
    assert 'ECE' in text and f"calibrated (T={temperatures['tta']:.3f})" in text


@pytest.fixture
def calibrated_checkpoint(tmp_path):
    path = str(tmp_path / 'model.pth')
    save_checkpoint(build_model('cifarnet'), None, 1, 0.5, path, arch='cifarnet', val_accuracy=50.0)
    update_checkpoint(path, temperature={'plain': 0.5, 'tta': 0.6})
    return path


def test_update_checkpoint_adds_metadata_and_keeps_the_weights(calibrated_checkpoint):
    checkpoint = read_checkpoint(calibrated_checkpoint)
    assert checkpoint['temperature'] == {'plain': 0.5, 'tta': 0.6}
    assert checkpoint['val_accuracy'] == 50.0 and checkpoint['arch'] == 'cifarnet'
    model, meta = load_classifier(calibrated_checkpoint, torch.device('cpu'))
    assert 'model_state_dict' not in meta and meta['arch'] == 'cifarnet'
    assert temperature_for(meta, tta=False) == 0.5 and temperature_for(meta, tta=True) == 0.6
    assert temperature_for({}, tta=False) is None


def test_calibrated_predictions_keep_the_order_and_sharpen_with_a_low_temperature(calibrated_checkpoint, tmp_path):
    image = tmp_path / 'x.png'
    Image.fromarray((np.random.default_rng(1).random((40, 40, 3)) * 255).astype('uint8')).save(image)
    model, _ = load_classifier(calibrated_checkpoint, torch.device('cpu'))
    raw = predict_topk(str(image), model, torch.device('cpu'), k=10)
    sharp = predict_topk(str(image), model, torch.device('cpu'), k=10, temperature=0.5)
    assert [n for n, _ in raw] == [n for n, _ in sharp]
    assert sharp[0][1] >= raw[0][1] and sum(c for _, c in sharp) == pytest.approx(100.0, abs=1e-3)
    assert predict_main([str(image), '--model', calibrated_checkpoint, '--tta', '--top-k', '1']) == 0


def test_top_k_must_be_at_least_one(calibrated_checkpoint, tmp_path):
    with pytest.raises(SystemExit):
        predict_main([str(tmp_path / 'x.png'), '--model', calibrated_checkpoint, '--top-k', '0'])


def test_the_confusion_matrix_with_tta_counts_every_image_once():
    loader = [(torch.randn(5, 3, 32, 32), torch.tensor([0, 1, 2, 3, 4]))]
    cm = compute_confusion_matrix(build_model('lenet'), loader, torch.device('cpu'), tta=True)
    assert cm.shape == (10, 10) and cm.sum() == 5 and cm[:5].sum() == 5
