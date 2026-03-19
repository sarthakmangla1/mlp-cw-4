"""
Benchmark and initial analysis of the trained ResNet-18 baseline.

Run from the project root after training:
    python scripts/benchmark.py --checkpoint checkpoints/baseline.pt

Produces:
  results/benchmark.json              — all numeric results
  results/plots/training_curves.pdf   — loss + accuracy over epochs
  results/plots/confusion_matrix.pdf  — per-class confusion
  results/plots/per_class_acc.pdf     — bar chart of per-class accuracy
  results/plots/model_summary.pdf     — params / FLOPs / size / latency table

Prints a clean summary to stdout.
"""

import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import get_cifar10_loaders, CIFAR10_CLASSES
from models import resnet18_cifar
from utils.metrics import model_report

sns.set_theme(style="whitegrid", palette="colorblind", font_scale=1.1)
PLOT_DIR = "./results/plots"


def _save(fig, name):
    os.makedirs(PLOT_DIR, exist_ok=True)
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Training curves ──────────────────────────────────────────────────────────

def plot_training_curves(history: list[dict]):
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Train")
    axes[0].plot(epochs, [r["val_loss"]   for r in history], label="Val")
    axes[0].set(xlabel="Epoch", ylabel="Cross-Entropy Loss", title="Loss")
    axes[0].legend()

    # Accuracy
    axes[1].plot(epochs, [r["train_acc"] for r in history], label="Train")
    axes[1].plot(epochs, [r["val_acc"]   for r in history], label="Val")
    best = max(history, key=lambda r: r["val_acc"])
    axes[1].axhline(best["val_acc"], color="gray", linestyle="--", alpha=0.6,
                    label=f"Best val {best['val_acc']:.2f}% (ep {best['epoch']})")
    axes[1].set(xlabel="Epoch", ylabel="Top-1 Accuracy (%)", title="Accuracy")
    axes[1].legend()

    fig.suptitle("ResNet-18 CIFAR-10 — Baseline Training", fontsize=13, y=1.01)
    fig.tight_layout()
    _save(fig, "training_curves.pdf")


# ── Confusion matrix + per-class accuracy ───────────────────────────────────

def get_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            preds = model(x.to(device)).argmax(1).cpu()
            all_preds.append(preds)
            all_labels.append(y)
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def plot_confusion_matrix(preds, labels):
    cm = confusion_matrix(labels, preds, normalize="true")  # row-normalized
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm * 100, annot=True, fmt=".1f", cmap="Blues", ax=ax,
        xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES,
        linewidths=0.3, cbar_kws={"label": "Recall (%)"},
    )
    ax.set(xlabel="Predicted", ylabel="True",
           title="Confusion Matrix — ResNet-18 CIFAR-10 (% recall per class)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    _save(fig, "confusion_matrix.pdf")
    return cm


def plot_per_class_accuracy(preds, labels):
    per_class = []
    for i in range(10):
        mask = labels == i
        acc = (preds[mask] == labels[mask]).mean() * 100
        per_class.append(acc)

    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["#0077BB" if a >= 90 else "#EE7733" if a >= 85 else "#CC3311"
              for a in per_class]
    bars = ax.bar(CIFAR10_CLASSES, per_class, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(np.mean(per_class), color="gray", linestyle="--", label=f"Mean {np.mean(per_class):.1f}%")
    ax.set(ylabel="Accuracy (%)", title="Per-Class Top-1 Accuracy — ResNet-18 CIFAR-10",
           ylim=(min(per_class) - 5, 102))
    ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=9)
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    _save(fig, "per_class_acc.pdf")
    return per_class


# ── Model summary table ──────────────────────────────────────────────────────

def plot_model_summary(report: dict):
    rows = [
        ["Parameters (M)",     f"{report['total_params']/1e6:.2f}"],
        ["MACs (M)",           f"{report['macs_M']}"],
        ["Model size (MB)",    f"{report['size_mb']}"],
        ["Latency mean (ms)",  f"{report['latency_mean_ms']}"],
        ["Latency p95 (ms)",   f"{report['latency_p95_ms']}"],
    ]
    fig, ax = plt.subplots(figsize=(5, 2.5))
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=["Metric", "Value"],
        cellLoc="center", loc="center",
        bbox=[0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#0077BB")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f0f4f8")
    ax.set_title("ResNet-18 CIFAR-10 — Model Summary (CPU)", pad=10)
    fig.tight_layout()
    _save(fig, "model_summary.pdf")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  type=str, required=True)
    p.add_argument("--history",     type=str, default="./results/train_history.json")
    p.add_argument("--data-dir",    type=str, default="./data/cifar10")
    p.add_argument("--workers",     type=int, default=4)
    args = p.parse_args()

    device = torch.device("cpu")  # benchmark on CPU for reproducible latency

    _, test_loader = get_cifar10_loaders(args.data_dir, batch_size=256, num_workers=args.workers)

    model = resnet18_cifar(checkpoint=args.checkpoint).to(device)
    criterion = nn.CrossEntropyLoss()

    print("\n── Model report ──────────────────────────────────────────")
    report = model_report(model, label="ResNet-18 CIFAR-10")
    for k, v in report.items():
        print(f"  {k:<25} {v}")

    print("\n── Evaluating on test set ────────────────────────────────")
    model.eval()
    loss, acc = 0.0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x)
            loss += criterion(logits, y).item() * x.size(0)
            preds = logits.argmax(1)
            acc += preds.eq(y).sum().item()
            all_preds.append(preds.numpy())
            all_labels.append(y.numpy())
    n = len(test_loader.dataset)
    final_loss = loss / n
    final_acc  = acc / n * 100
    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    print(f"  Test loss:     {final_loss:.4f}")
    print(f"  Test accuracy: {final_acc:.2f}%")

    print("\n── Generating plots ──────────────────────────────────────")
    if os.path.exists(args.history):
        with open(args.history) as f:
            history = json.load(f)
        plot_training_curves(history)
    else:
        print(f"  [skip] Training history not found at {args.history}")

    plot_confusion_matrix(preds, labels)
    per_class = plot_per_class_accuracy(preds, labels)
    plot_model_summary(report)

    print("\n── Per-class accuracy ────────────────────────────────────")
    for cls, acc_c in zip(CIFAR10_CLASSES, per_class):
        bar = "█" * int(acc_c / 2)
        print(f"  {cls:<12} {acc_c:5.1f}%  {bar}")

    print("\n── Summary ───────────────────────────────────────────────")
    print(f"  Overall test accuracy : {final_acc:.2f}%")
    print(f"  Parameters            : {report['total_params']/1e6:.2f}M")
    print(f"  MACs                  : {report['macs_M']}M")
    print(f"  Model size            : {report['size_mb']} MB")
    print(f"  CPU latency (mean)    : {report['latency_mean_ms']} ms")

    results = {
        "checkpoint": args.checkpoint,
        "test_loss": final_loss,
        "test_acc": final_acc,
        "per_class_acc": dict(zip(CIFAR10_CLASSES, per_class)),
        **report,
    }
    os.makedirs("./results", exist_ok=True)
    with open("./results/benchmark.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n  Full results saved: results/benchmark.json")


if __name__ == "__main__":
    main()
