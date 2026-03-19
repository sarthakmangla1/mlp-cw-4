"""
Training and evaluation loops.
"""

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in tqdm(loader, desc="  train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += logits.argmax(1).eq(y).sum().item()
        n += x.size(0)
    return total_loss / n, correct / n * 100.0


def evaluate(model, loader, criterion, device):
    """Returns (loss, top1_accuracy %)."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += criterion(logits, y).item() * x.size(0)
            correct += logits.argmax(1).eq(y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n * 100.0


def train(
    model,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float = 0.1,
    weight_decay: float = 5e-4,
    device: torch.device = None,
    label: str = "train",
) -> list[dict]:
    """
    Standard training loop: SGD + momentum + cosine LR decay.
    Returns per-epoch history as list of dicts.

    LR schedule: cosine anneal from lr → 0 over `epochs` epochs.
    Optimizer: SGD with momentum=0.9 (standard for CIFAR-10 papers).
    """
    if device is None:
        device = torch.device("cpu")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        row = dict(
            epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
            val_loss=val_loss, val_acc=val_acc,
            lr=optimizer.param_groups[0]["lr"], elapsed=time.time() - t0
        )
        history.append(row)
        print(
            f"[{label}] {epoch:>3}/{epochs} "
            f"| tr_loss={tr_loss:.4f} tr_acc={tr_acc:.2f}%"
            f"| val_loss={val_loss:.4f} val_acc={val_acc:.2f}%"
            f"| lr={row['lr']:.5f} ({row['elapsed']:.1f}s)"
        )
    return history
