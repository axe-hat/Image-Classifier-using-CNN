#!/usr/bin/env python3
"""Command line for the CIFAR-10 CNN classifier.

    python run.py train                      train the default CNN (downloads CIFAR-10 on first run)
    python run.py train --arch lenet         train the small original baseline instead
    python run.py evaluate                   test-set metrics for a checkpoint (and a confusion-matrix image)
    python run.py evaluate --tta             the same, also looking at each image's mirror image
    python run.py predict cat.jpg dog.png    predict the class of images
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from config import MODEL_PATH, TrainConfig  # noqa: E402

DEFAULTS = TrainConfig()


def cmd_train(args: argparse.Namespace) -> int:
    from train import train
    cfg = TrainConfig(arch=args.arch, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                      weight_decay=args.weight_decay, label_smoothing=args.label_smoothing, val_size=args.val_size,
                      patience=args.patience, seed=args.seed, num_workers=args.workers, dataset=args.dataset,
                      limit=args.limit, data_root=args.data, output=args.output, device=args.device)
    train(cfg)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from data import get_test_loader
    from evaluate import compute_confusion_matrix, format_metrics, plot_confusion_matrix, summarize
    from predict import load_model
    from utils import select_device

    device = select_device(args.device)
    try:
        model = load_model(args.model, device)
    except FileNotFoundError:
        print(f'Error: no checkpoint at {args.model}. Train one first: python run.py train')
        return 1
    loader = get_test_loader(args.batch_size, dataset=args.dataset, data_root=args.data, num_workers=args.workers)
    confusion = compute_confusion_matrix(model, loader, device, tta=args.tta)
    print(f"\nTest set{' with flip test-time augmentation' if args.tta else ''}:")
    print(format_metrics(summarize(confusion)) + '\n')
    if args.plot:
        plot_confusion_matrix(confusion, args.plot)
        print(f'Confusion matrix saved to {args.plot}')
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from predict import main as predict_main
    argv = [*args.images, '--model', args.model, '--top-k', str(args.top_k)]
    argv += ['--tta'] * args.tta
    if args.device:
        argv += ['--device', args.device]
    return predict_main(argv)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='CIFAR-10 CNN classifier', formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__.split('\n\n', 1)[1])
    sub = parser.add_subparsers(dest='command', required=True)

    tr = sub.add_parser('train', help='train a model')
    tr.add_argument('--arch', default=DEFAULTS.arch, choices=['cifarnet', 'lenet'])
    tr.add_argument('--epochs', type=int, default=DEFAULTS.epochs)
    tr.add_argument('--batch-size', type=int, default=DEFAULTS.batch_size)
    tr.add_argument('--lr', type=float, default=DEFAULTS.lr, help='peak learning rate (one-cycle)')
    tr.add_argument('--weight-decay', type=float, default=DEFAULTS.weight_decay)
    tr.add_argument('--label-smoothing', type=float, default=DEFAULTS.label_smoothing)
    tr.add_argument('--val-size', type=int, default=DEFAULTS.val_size, help='training images held out for validation')
    tr.add_argument('--patience', type=int, default=DEFAULTS.patience, help='early stopping patience (epochs)')
    tr.add_argument('--seed', type=int, default=DEFAULTS.seed)
    tr.add_argument('--limit', type=int, default=None, help='use only this many training images (quick runs)')
    tr.add_argument('--output', default=MODEL_PATH, help=f'checkpoint path (default: {MODEL_PATH})')
    tr.set_defaults(func=cmd_train)

    ev = sub.add_parser('evaluate', help='test-set metrics for a checkpoint')
    ev.add_argument('--model', default=MODEL_PATH)
    ev.add_argument('--batch-size', type=int, default=256)
    ev.add_argument('--plot', default=None, help='also save the confusion matrix as this image (e.g. confusion.png)')
    ev.add_argument('--tta', action='store_true', help='flip test-time augmentation')
    ev.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser('predict', help='predict the class of images')
    pr.add_argument('images', nargs='+')
    pr.add_argument('--model', default=MODEL_PATH)
    pr.add_argument('--top-k', type=int, default=3)
    pr.add_argument('--tta', action='store_true', help='flip test-time augmentation')
    pr.set_defaults(func=cmd_predict)

    for p in (tr, ev, pr):
        p.add_argument('--device', default=None, help='cpu, cuda or mps (default: auto)')
    for p in (tr, ev):
        p.add_argument('--dataset', default='cifar10', choices=['cifar10', 'fake'],
                       help="'fake' runs on random images with no download (smoke tests)")
        p.add_argument('--data', default=DEFAULTS.data_root, help='where CIFAR-10 is downloaded')
        p.add_argument('--workers', type=int, default=DEFAULTS.num_workers, help='data loading processes')

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
