"""End to end through the command line, as a user runs it: python run.py train, evaluate, calibrate, predict.

The first test runs everywhere (random images, no download). The second checks the real numbers on CIFAR-10 with
a trained checkpoint; it runs when CNN_REAL_E2E=1 and the dataset and checkpoint are present.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def cli(*args, check=True):
    result = subprocess.run([sys.executable, str(ROOT / 'run.py'), *map(str, args)], capture_output=True,
                            text=True, cwd=ROOT, timeout=900)
    if check:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_train_evaluate_calibrate_and_predict_from_the_command_line(tmp_path):
    model, data = tmp_path / 'model.pth', tmp_path / 'data'
    common = ['--dataset', 'fake', '--data', data, '--workers', 0, '--device', 'cpu']

    out = cli('train', '--epochs', 2, '--limit', 128, '--batch-size', 32, '--output', model, *common).stdout
    assert 'Epoch   2/2' in out and 'With flip test-time augmentation' in out
    for suffix in ('.pth', '.metrics.json', '.history.json', '.confusion.png'):
        assert (tmp_path / f'model{suffix}').exists(), suffix
    metrics = json.loads((tmp_path / 'model.metrics.json').read_text())
    assert set(metrics['calibration']) == {'uncalibrated', 'calibrated'}
    assert set(metrics['with_tta']) == {'accuracy', 'macro_f1', 'calibration'}

    out = cli('evaluate', '--model', model, '--tta', '--plot', tmp_path / 'cm.png', *common).stdout
    assert 'with flip test-time augmentation' in out and 'calibrated (T=' in out
    assert (tmp_path / 'cm.png').stat().st_size > 0

    out = cli('calibrate', '--model', model, *common).stdout
    assert re.search(r'Fitted on [\d,]+ validation images: temperature \d+\.\d{3}', out)

    image = tmp_path / 'photo.png'
    Image.fromarray((np.random.default_rng(0).random((64, 48, 3)) * 255).astype('uint8')).save(image)
    out = cli('predict', image, '--model', model, '--tta', '--top-k', 2, '--device', 'cpu').stdout
    assert re.fullmatch(r'.*photo\.png: \w+ \d+\.\d%, \w+ \d+\.\d%\s*', out, flags=re.S)

    missing = cli('predict', image, '--model', tmp_path / 'none.pth', check=False)
    assert missing.returncode == 1 and 'no checkpoint' in missing.stdout


REAL_CHECKPOINT = ROOT / 'checkpoints' / 'cnn.pth'
REAL_DATA = ROOT / 'data' / 'cifar-10-batches-py'


@pytest.mark.skipif(os.environ.get('CNN_REAL_E2E') != '1' or not REAL_CHECKPOINT.exists() or not REAL_DATA.exists(),
                    reason='set CNN_REAL_E2E=1, with CIFAR-10 in data/ and a trained checkpoints/cnn.pth')
def test_on_real_cifar10_tta_helps_and_calibration_lowers_the_ece(tmp_path):
    model = tmp_path / 'cnn.pth'
    shutil.copy(REAL_CHECKPOINT, model)                  # calibrate writes into the checkpoint: work on a copy
    data = ['--data', ROOT / 'data', '--workers', 0]

    def scores(out):
        accuracy = float(re.search(r'Overall accuracy: ([\d.]+)%', out).group(1))
        rows = re.finditer(r'^(uncalibrated|calibrated) \(T=[\d.]+\)\s+([\d.]+)%', out, flags=re.M)
        ece = {m.group(1): float(m.group(2)) for m in rows}
        return accuracy, ece

    cli('calibrate', '--model', model, *data)
    plain_acc, plain_ece = scores(cli('evaluate', '--model', model, *data).stdout)
    tta_acc, tta_ece = scores(cli('evaluate', '--model', model, '--tta', *data).stdout)

    assert plain_acc >= 80.0
    assert tta_acc >= plain_acc
    assert plain_ece['calibrated'] < plain_ece['uncalibrated']
    assert tta_ece['calibrated'] < tta_ece['uncalibrated']
