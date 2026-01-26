#!/usr/bin/env python3
"""CLI entry point for the CIFAR-10 CNN classifier.

Usage:
    python run.py train              Train the model
    python run.py evaluate           Evaluate model on test set
    python run.py predict <image>    Predict class of a single image
"""

import argparse
import sys
import os

# Ensure src/ is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))


def cmd_train(args: argparse.Namespace) -> None:
    """Run training pipeline."""
    from train import train
    train()


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Run evaluation on the test set."""
    import torch
    from model import ConvNet
    from data import get_test_loader
    from evaluate import print_metrics
    from config import MODEL_PATH

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ConvNet().to(device)

    checkpoint_path = args.model if args.model else MODEL_PATH
    if not os.path.isfile(checkpoint_path):
        print(f'Error: No model found at {checkpoint_path}')
        sys.exit(1)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    print_metrics(model, get_test_loader(), device)


def cmd_predict(args: argparse.Namespace) -> None:
    """Predict class for a single image."""
    import torch
    from predict import load_model, predict_image
    from config import MODEL_PATH

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_path = args.model if args.model else MODEL_PATH

    try:
        model = load_model(checkpoint_path, device)
    except FileNotFoundError:
        print(f'Error: Model not found at {checkpoint_path}')
        sys.exit(1)

    try:
        class_name, confidence = predict_image(args.image, model, device)
    except FileNotFoundError:
        print(f'Error: Image not found at {args.image}')
        sys.exit(1)

    print(f'Predicted class: {class_name}')
    print(f'Confidence: {confidence:.2f}%')


def main() -> None:
    """Parse arguments and dispatch to subcommand."""
    parser = argparse.ArgumentParser(
        description='CIFAR-10 CNN Classifier',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Examples:\n'
               '  python run.py train\n'
               '  python run.py evaluate\n'
               '  python run.py predict path/to/image.png\n',
    )
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Train subcommand
    train_parser = subparsers.add_parser('train', help='Train the CNN model')
    train_parser.set_defaults(func=cmd_train)

    # Evaluate subcommand
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate on test set')
    eval_parser.add_argument(
        '--model', type=str, default=None,
        help='Path to model checkpoint'
    )
    eval_parser.set_defaults(func=cmd_evaluate)

    # Predict subcommand
    pred_parser = subparsers.add_parser('predict', help='Predict single image')
    pred_parser.add_argument('image', type=str, help='Path to image file')
    pred_parser.add_argument(
        '--model', type=str, default=None,
        help='Path to model checkpoint'
    )
    pred_parser.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == '__main__':
    main()
