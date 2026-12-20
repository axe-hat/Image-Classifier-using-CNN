import json

import numpy as np
import pytest
import torch
from PIL import Image

from config import CLASSES, TrainConfig
from model import build_model
from predict import load_model, predict_image, predict_topk
from predict import main as predict_main
from train import train
from utils import save_checkpoint


def test_a_short_training_run_on_random_images_writes_every_output(tmp_path):
    out = tmp_path / 'model.pth'
    cfg = TrainConfig(dataset='fake', epochs=2, batch_size=32, limit=128, num_workers=0, output=str(out),
                      data_root=str(tmp_path / 'data'), device='cpu')
    result = train(cfg)
    assert out.exists() and len(result['history']) == 2
    assert {'train_loss', 'val_loss', 'val_accuracy', 'lr'} <= set(result['history'][0])
    metrics = json.loads((tmp_path / 'model.metrics.json').read_text())
    assert 0.0 <= metrics['accuracy'] <= 100.0 and set(metrics['per_class']) == set(CLASSES)
    assert (tmp_path / 'model.history.json').exists() and (tmp_path / 'model.confusion.png').exists()


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / 'model.pth'
    save_checkpoint(build_model('cifarnet'), None, 0, 1.0, str(path), arch='cifarnet')
    return str(path)


@pytest.fixture
def image(tmp_path):
    path = tmp_path / 'photo.jpg'
    Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype('uint8')).save(path)
    return str(path)


def test_predictions_are_ranked_probabilities_over_the_ten_classes(checkpoint, image):
    model = load_model(checkpoint, torch.device('cpu'))
    ranked = predict_topk(image, model, torch.device('cpu'), k=10)
    assert [name for name, _ in ranked] and set(name for name, _ in ranked) == set(CLASSES)
    confidences = [c for _, c in ranked]
    assert confidences == sorted(confidences, reverse=True) and sum(confidences) == pytest.approx(100.0, abs=1e-3)
    assert predict_image(image, model, torch.device('cpu')) == ranked[0]


def test_the_architecture_is_read_from_the_checkpoint(checkpoint, tmp_path):
    assert type(load_model(checkpoint, torch.device('cpu'))).__name__ == 'CifarNet'
    legacy = tmp_path / 'legacy.pth'
    torch.save(build_model('lenet').state_dict(), legacy)       # the original project's format
    assert type(load_model(str(legacy), torch.device('cpu'))).__name__ == 'ConvNet'


def test_the_predict_command_reports_bad_paths_and_exits_1(checkpoint, image, tmp_path, capsys):
    assert predict_main([image, '--model', checkpoint, '--top-k', '2']) == 0
    assert predict_main([str(tmp_path / 'missing.png'), '--model', checkpoint]) == 1
    assert predict_main([image, '--model', str(tmp_path / 'none.pth')]) == 1
    out = capsys.readouterr().out
    assert 'photo.jpg:' in out and 'cannot read the image' in out and 'no checkpoint' in out
