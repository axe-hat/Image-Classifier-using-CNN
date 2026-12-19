"""Training for the CIFAR-10 CNN classifier.

Each epoch trains on the training split and is then measured on the held-out validation split. The checkpoint
with the best validation accuracy is kept, training stops early when the validation loss stops improving, a
temperature is fitted on the validation split to calibrate the confidences, and the best checkpoint is finally
evaluated once on the test set (with and without flip test-time augmentation).
"""

import json
import os
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import CLASSES, TrainConfig
from data import get_loaders
from evaluate import assess, fit_temperatures, format_metrics, plot_confusion_matrix
from model import build_model, count_parameters
from utils import EarlyStopping, load_checkpoint, save_checkpoint, select_device, set_seed, update_checkpoint


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device,
              optimizer: Optional[torch.optim.Optimizer] = None,
              scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
              scaler: Optional[torch.amp.GradScaler] = None) -> Tuple[float, float]:
    """One pass over `loader`: trains when an optimizer is given, otherwise only measures. Returns
    (mean loss, accuracy in percent)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    use_amp = scaler is not None and scaler.is_enabled()
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)
    return total_loss / max(seen, 1), 100.0 * correct / max(seen, 1)


def train(cfg: Optional[TrainConfig] = None) -> Dict:
    """Train, keep the best checkpoint, evaluate it on the test set. Returns the test metrics and the history,
    and writes them next to the checkpoint (<name>.metrics.json, <name>.history.json, <name>.confusion.png)."""
    cfg = cfg or TrainConfig()
    set_seed(cfg.seed)
    device = select_device(cfg.device)
    train_loader, val_loader, test_loader = get_loaders(cfg)

    model = build_model(cfg.arch, num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, nesterov=True,
                                weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr, epochs=cfg.epochs,
                                                    steps_per_epoch=len(train_loader))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
    early_stopping = EarlyStopping(patience=cfg.patience)

    print(f'Training {cfg.arch} ({count_parameters(model):,} parameters) on {device} for up to {cfg.epochs} '
          f'epochs: {len(train_loader.dataset):,} training and {len(val_loader.dataset):,} validation images')
    best_accuracy, history = -1.0, []
    for epoch in range(1, cfg.epochs + 1):
        started = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer, scheduler, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history.append({'epoch': epoch, 'train_loss': train_loss, 'train_accuracy': train_acc,
                        'val_loss': val_loss, 'val_accuracy': val_acc, 'lr': scheduler.get_last_lr()[0],
                        'seconds': round(time.perf_counter() - started, 1)})
        marker = ''
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            save_checkpoint(model, optimizer, epoch, val_loss, cfg.output, arch=cfg.arch, classes=list(CLASSES),
                            val_accuracy=val_acc, config=cfg.to_dict())
            marker = '  (best, saved)'
        print(f'Epoch {epoch:>3}/{cfg.epochs}  train loss {train_loss:.4f} acc {train_acc:5.2f}%  '
              f'val loss {val_loss:.4f} acc {val_acc:5.2f}%  {history[-1]["seconds"]}s{marker}')
        if early_stopping(val_loss):
            break

    load_checkpoint(cfg.output, model)
    temperatures = fit_temperatures(model, val_loader, device)
    update_checkpoint(cfg.output, temperature=temperatures)
    summary = assess(model, test_loader, device, temperature=temperatures['plain'])
    summary['best_val_accuracy'] = best_accuracy
    with_tta = assess(model, test_loader, device, tta=True, temperature=temperatures['tta'])
    summary['with_tta'] = {k: with_tta[k] for k in ('accuracy', 'macro_f1', 'calibration')}
    print('\nTest set, best checkpoint:\n' + format_metrics(summary))
    print(f"With flip test-time augmentation: accuracy {with_tta['accuracy']:.2f}%, "
          f"macro F1 {with_tta['macro_f1']:.4f}")

    stem = os.path.splitext(cfg.output)[0]
    with open(f'{stem}.history.json', 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    with open(f'{stem}.metrics.json', 'w', encoding='utf-8') as f:
        json.dump({k: v for k, v in summary.items() if k != 'confusion_matrix'}, f, indent=2)
    plot_confusion_matrix(torch.tensor(summary['confusion_matrix']).numpy(), f'{stem}.confusion.png')
    print(f'\nSaved {cfg.output}, {stem}.metrics.json, {stem}.history.json and {stem}.confusion.png')
    return {'test': summary, 'history': history}


if __name__ == '__main__':
    train()
