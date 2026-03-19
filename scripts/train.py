# Train ResNet-18 on CIFAR-10. Saves checkpoint + per-epoch history.
# Usage: python scripts/train.py
# Expected: ~94-95% top-1 accuracy after 200 epochs.

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import get_cifar10_loaders
from models import resnet18_cifar
from utils import train


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")   # Colab GPU / cluster
    if torch.backends.mps.is_available():
        return torch.device("mps")    # Apple Silicon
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

    os.makedirs("./results", exist_ok=True)
    history = train(
        model, train_loader, test_loader,
        epochs=args.epochs, lr=args.lr, weight_decay=args.wd,
        device=device, label="baseline",
        progress_path="./results/progress.json",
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
