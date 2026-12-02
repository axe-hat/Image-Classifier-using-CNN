import pytest
import torch

from model import CifarNet, ConvNet, build_model, count_parameters


@pytest.mark.parametrize('arch', ['cifarnet', 'lenet'])
def test_each_architecture_maps_a_batch_of_cifar_images_to_ten_logits(arch):
    model = build_model(arch).eval()
    with torch.no_grad():
        out = model(torch.randn(4, 3, 32, 32))
    assert out.shape == (4, 10)


def test_the_baseline_keeps_its_original_size_and_the_default_is_larger():
    assert count_parameters(ConvNet()) == 62006
    assert 1_000_000 < count_parameters(CifarNet()) < 1_300_000


def test_an_unknown_architecture_is_refused_by_name():
    with pytest.raises(ValueError, match='resnet'):
        build_model('resnet')
