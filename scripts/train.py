"""
Train ResNet-18 on CIFAR-10 and save the baseline checkpoint.

Run from the project root:
    python scripts/train.py

Key hyperparameters follow the standard CIFAR-10 recipe used across papers:
  - SGD + Nesterov momentum, weight decay 5e-4
  - Cosine LR anneal from 0.1 → 0
  - 200 epochs, batch 128
  - Random crop + horizontal flip augmentation

Expected result: ~94-95% top-1 accuracy.

Outputs:
  checkpoints/baseline.pt   — model state_dict
  results/train_history.json — per-epoch loss/accuracy
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import get_cifar10_loaders
from models import resnet18_cifar
from utils import train, evaluate
from utils.metrics import model_report


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",    type=int,   default=200)
    p.add_argument("--lr",        type=float, default=0.1)
    p.add_argument("--wd",        type=float, default=5e-4)
    p.add_argument("--batch",     type=int,   default=128)
    p.add_argument("--workers",   type=int,   default=4)
    p.add_argument("--data-dir",  type=str,   default="./data/cifar10")
    p.add_argument("--save",      type=str,   default="./checkpoints/baseline.pt")
    args = p.parse_args()

    device = get_device()
    print(f"Device: {device}")

    train_loader, test_loader = get_cifar10_loaders(
        args.data_dir, batch_size=args.batch, num_workers=args.workers
    )

    model = resnet18_cifar(num_classes=10).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")

    history = train(
        model, train_loader, test_loader,
        epochs=args.epochs, lr=args.lr, weight_decay=args.wd,
        device=device, label="baseline",
    )

    best = max(history, key=lambda r: r["val_acc"])
    print(f"\nBest val accuracy: {best['val_acc']:.2f}% at epoch {best['epoch']}")
    print(f"Final val accuracy: {history[-1]['val_acc']:.2f}%")

    os.makedirs(os.path.dirname(args.save), exist_ok=True)
    torch.save(model.state_dict(), args.save)
    print(f"Checkpoint saved: {args.save}")

    os.makedirs("./results", exist_ok=True)
    with open("./results/train_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("Training history saved: results/train_history.json")


if __name__ == "__main__":
    main()
