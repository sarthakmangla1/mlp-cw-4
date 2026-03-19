# mlp-cw-4 — Claude Context

## What this project is
ResNet-18 trained on CIFAR-10 as a clean, reproducible **baseline** for model compression research.
The baseline is the foundation for experimenting with pruning, quantization, knowledge distillation, or any combination — direction TBD.

## Key facts

- **Model**: ResNet-18 adapted for CIFAR-10 (32×32 images). `conv1` is 3×3 stride-1, no maxpool. See `models/resnet18_cifar.py`.
- **Dataset**: CIFAR-10, 10 classes, 50k train / 10k test. Downloaded automatically to `data/cifar10/`.
- **Target baseline accuracy**: ~94–95% top-1 on CIFAR-10 test set (standard for ResNet-18 CIFAR).
- **Python env**: `mlp-cw4` conda environment. Activate with `conda activate mlp-cw4`. Interpreter: `/opt/anaconda3/envs/mlp-cw4/bin/python` (or use `/opt/anaconda3/bin/python` if env not created yet).
- **Apple Silicon (MPS)**: Training uses MPS if available, falls back to CUDA then CPU.

## Project structure

```
mlp-cw-4/
├── models/resnet18_cifar.py   # CIFAR-adapted ResNet-18
├── data/cifar10.py            # CIFAR-10 data loading
├── utils/
│   ├── train_eval.py          # Training + eval loops
│   └── metrics.py             # FLOPs, latency, params, size
├── scripts/
│   ├── train.py               # Train the baseline
│   └── benchmark.py           # Full benchmark report + plots
├── results/                   # Generated outputs (gitignored)
│   └── plots/                 # PDF figures
├── checkpoints/               # Saved .pt files (gitignored)
├── environment.yml            # Conda environment spec
└── requirements.txt
```

## Workflow

1. `python scripts/train.py` → trains baseline, saves `checkpoints/baseline.pt`
2. `python scripts/benchmark.py --checkpoint checkpoints/baseline.pt` → full report

## Coding conventions
- No type annotation changes unless the user asks.
- Keep functions short. No premature abstraction.
- All scripts runnable from the project root as `python scripts/foo.py`.
- PyTorch native quantization (CPU only) — no external quantization libraries needed for baseline.
- Plots saved as PDF to `results/plots/`. All numeric results saved to `results/results.json`.
