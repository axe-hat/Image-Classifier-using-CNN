import pytest
import torch
from PIL import Image

from data import get_test_transforms, get_train_transforms, split_indices
from model import build_model
from utils import EarlyStopping, load_checkpoint, read_checkpoint, save_checkpoint, select_device


def test_early_stopping_waits_patience_epochs_without_a_better_loss():
    stop = EarlyStopping(patience=2, min_delta=0.01, verbose=False)
    assert [stop(loss) for loss in (1.0, 0.9, 0.895, 0.95, 0.80, 0.81, 0.82)] == \
           [False, False, False, True, True, True, True]


def test_early_stopping_counts_from_the_last_improvement():
    stop = EarlyStopping(patience=2, verbose=False)
    assert [stop(loss) for loss in (1.0, 1.1, 0.9, 1.0, 1.0)] == [False, False, False, False, True]


def test_a_checkpoint_round_trips_with_its_metadata(tmp_path):
    model = build_model('cifarnet')
    path = str(tmp_path / 'sub' / 'model.pth')
    save_checkpoint(model, None, 3, 0.5, path, arch='cifarnet', val_accuracy=81.5)
    other = build_model('cifarnet')
    assert load_checkpoint(path, other) == (3, 0.5)
    assert read_checkpoint(path)['arch'] == 'cifarnet' and read_checkpoint(path)['val_accuracy'] == 81.5
    for a, b in zip(model.state_dict().values(), other.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_a_weights_only_file_from_the_original_version_still_reads(tmp_path):
    path = str(tmp_path / 'old.pth')
    torch.save(build_model('lenet').state_dict(), path)
    assert set(read_checkpoint(path)) == {'model_state_dict'}


def test_a_missing_checkpoint_says_so():
    with pytest.raises(FileNotFoundError):
        read_checkpoint('does/not/exist.pth')


def test_the_named_device_is_used():
    assert select_device('cpu').type == 'cpu'


def test_the_validation_split_is_repeatable_disjoint_and_complete():
    train, val = split_indices(100, 10, seed=7)
    assert (train, val) == split_indices(100, 10, seed=7)
    assert len(val) == 10 and not set(train) & set(val) and sorted(train + val) == list(range(100))
    assert split_indices(100, 10, seed=8) != (train, val)
    with pytest.raises(ValueError):
        split_indices(10, 10, seed=0)


def test_transforms_give_normalized_3x32x32_tensors():
    image = Image.new('RGB', (32, 32), (128, 64, 200))
    for transform in (get_train_transforms(), get_test_transforms()):
        tensor = transform(image)
        assert tensor.shape == (3, 32, 32) and tensor.dtype == torch.float32
