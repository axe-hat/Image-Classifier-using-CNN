"""CLI script to predict the class of a single image using a trained model."""

import argparse
import sys
from typing import Tuple

import torch
from PIL import Image

from model import ConvNet
from data import get_test_transforms
from config import CLASSES, MODEL_PATH


def load_model(checkpoint_path: str, device: torch.device) -> ConvNet:
    """Load a trained ConvNet from a checkpoint file.

    Args:
        checkpoint_path: Path to the saved checkpoint.
        device: Device to load the model onto.

    Returns:
        The loaded ConvNet model in eval mode.
    """
    model = ConvNet().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # Support both full checkpoint and raw state_dict formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model


def predict_image(
    image_path: str,
    model: ConvNet,
    device: torch.device,
) -> Tuple[str, float]:
    """Predict the class of a single image.

    Args:
        image_path: Path to the input image file.
        model: Trained ConvNet model.
        device: Device to run inference on.

    Returns:
        Tuple of (predicted_class_name, confidence_percentage).
    """
    transform = get_test_transforms()

    image = Image.open(image_path).convert('RGB')
    image = image.resize((32, 32))
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    class_name: str = CLASSES[predicted.item()]
    conf_pct: float = confidence.item() * 100.0
    return class_name, conf_pct


def main() -> None:
    """Parse arguments and run prediction."""
    parser = argparse.ArgumentParser(
        description='Predict CIFAR-10 class for a single image'
    )
    parser.add_argument(
        'image', type=str,
        help='Path to the input image file'
    )
    parser.add_argument(
        '--model', type=str, default=MODEL_PATH,
        help=f'Path to model checkpoint (default: {MODEL_PATH})'
    )
    parser.add_argument(
        '--device', type=str, default=None,
        help='Device to use (default: auto-detect cuda/cpu)'
    )
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        ('cuda' if torch.cuda.is_available() else 'cpu')
    )

    try:
        model = load_model(args.model, device)
    except FileNotFoundError:
        print(f'Error: Model checkpoint not found at {args.model}')
        sys.exit(1)

    try:
        class_name, confidence = predict_image(args.image, model, device)
    except FileNotFoundError:
        print(f'Error: Image not found at {args.image}')
        sys.exit(1)

    print(f'Predicted class: {class_name}')
    print(f'Confidence: {confidence:.2f}%')


if __name__ == '__main__':
    main()
