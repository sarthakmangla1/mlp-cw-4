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
    progress_path: str = None,
) -> list[dict]:
    """SGD + Nesterov + cosine LR. Returns per-epoch history as list of dicts.

    progress_path: if set, writes a small JSON status file after every epoch
                   so you can monitor training remotely (e.g. from your Mac via Drive).
    """
    import json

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

        if progress_path:
            best_so_far = max(history, key=lambda r: r["val_acc"])
            with open(progress_path, "w") as f:
                json.dump({
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "val_acc": round(val_acc, 2),
                    "best_val_acc": round(best_so_far["val_acc"], 2),
                    "best_epoch": best_so_far["epoch"],
                    "elapsed_s": round(row["elapsed"], 1),
                }, f, indent=2)

    return history
