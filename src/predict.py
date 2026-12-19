"""Predict the CIFAR-10 class of one or more images with a trained checkpoint."""

import argparse
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image

from config import CLASSES, IMAGE_SIZE, MODEL_PATH
from data import get_test_transforms
from evaluate import model_logits
from model import build_model
from utils import read_checkpoint, select_device


def load_classifier(checkpoint_path: str, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    """A trained model in eval mode, and the checkpoint's metadata (architecture, fitted temperatures, ...).
    Checkpoints saved by the original version of this project (weights only) load as the 'lenet' baseline."""
    checkpoint = read_checkpoint(checkpoint_path)
    model = build_model(checkpoint.get('arch', 'lenet'), num_classes=len(CLASSES)).to(device)
    model.load_state_dict(checkpoint.pop('model_state_dict'))
    model.eval()
    checkpoint.pop('optimizer_state_dict', None)
    return model, checkpoint


def load_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    """Load a trained model in eval mode (see load_classifier)."""
    return load_classifier(checkpoint_path, device)[0]


def temperature_for(meta: Dict[str, Any], tta: bool) -> Optional[float]:
    """The temperature fitted for this checkpoint and mode, or None for a checkpoint that was never calibrated."""
    return (meta.get('temperature') or {}).get('tta' if tta else 'plain')


@torch.no_grad()
def predict_topk(image_path: str, model: nn.Module, device: torch.device, k: int = 3, tta: bool = False,
                 temperature: float = 1.0) -> List[Tuple[str, float]]:
    """The k most likely classes for an image, as (class name, confidence in percent). Any size of image is
    accepted; it is resized to 32x32, the size the model was trained on. `tta` also looks at the mirror image;
    `temperature` (from calibration) rescales the confidences without changing their order."""
    image = Image.open(image_path).convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    tensor = get_test_transforms()(image).unsqueeze(0).to(device)
    model.eval()
    probabilities = torch.softmax(model_logits(model, tensor, tta) / temperature, dim=1)[0]
    confidences, indices = probabilities.topk(min(k, len(CLASSES)))
    return [(CLASSES[i], c * 100.0) for c, i in zip(confidences.tolist(), indices.tolist(), strict=True)]


def predict_image(image_path: str, model: nn.Module, device: torch.device) -> Tuple[str, float]:
    """The most likely class and its confidence in percent."""
    return predict_topk(image_path, model, device, k=1)[0]


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f'must be 1 or more, got {value}')
    return number


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description='Predict the CIFAR-10 class of images')
    parser.add_argument('images', nargs='+', help='image files (any size; resized to 32x32)')
    parser.add_argument('--model', default=MODEL_PATH, help=f'checkpoint (default: {MODEL_PATH})')
    parser.add_argument('--top-k', type=positive_int, default=3, help='how many classes to show (default 3)')
    parser.add_argument('--tta', action='store_true',
                        help='also look at the mirror image (flip test-time augmentation)')
    parser.add_argument('--uncalibrated', action='store_true',
                        help="show the network's raw confidences instead of the calibrated ones")
    parser.add_argument('--device', default=None, help='cpu, cuda or mps (default: auto)')
    args = parser.parse_args(argv)

    device = select_device(args.device)
    try:
        model, meta = load_classifier(args.model, device)
    except FileNotFoundError:
        print(f'Error: no checkpoint at {args.model}. Train one first: python run.py train')
        return 1
    temperature = None if args.uncalibrated else temperature_for(meta, args.tta)
    status = 0
    for path in args.images:
        try:
            ranked = predict_topk(path, model, device, args.top_k, tta=args.tta, temperature=temperature or 1.0)
        except (FileNotFoundError, OSError) as exc:
            print(f'{path}: cannot read the image ({exc.__class__.__name__})')
            status = 1
            continue
        print(f'{path}: ' + ', '.join(f'{name} {conf:.1f}%' for name, conf in ranked))
    return status


if __name__ == '__main__':
    sys.exit(main())
