# ResNet-18 CIFAR-10 — Baseline

ResNet-18 trained on CIFAR-10 as a baseline for model compression experiments (pruning, quantization).

## Getting started

```bash
git clone https://github.com/sarthakmangla1/mlp-cw-4.git
cd mlp-cw-4
pip install -r requirements.txt
```

Get `baseline.pt` from the shared Google Drive link and place it in `checkpoints/`.

Verify everything works:
```bash
python scripts/benchmark.py --checkpoint checkpoints/baseline.pt
```

CIFAR-10 downloads automatically on first run.

## Baseline numbers

| Metric | Value |
|--------|-------|
| Top-1 accuracy | 95.15% |
| Top-5 accuracy | 99.85% |
| Parameters | 11.17M |
| MACs | 557.89M |
| Model size (FP32) | 42.6 MB |
| CPU latency (ARM, batch=1) | 4.57 ms |

These are the reference numbers all compression experiments are compared against.

## Project structure

```
mlp-cw-4/
├── models/resnet18_cifar.py   # ResNet-18 adapted for 32×32 CIFAR images
├── data/cifar10.py            # CIFAR-10 data loading
├── utils/
│   ├── train_eval.py          # Training and evaluation loops
│   └── metrics.py             # FLOPs, latency, parameter counting
├── scripts/
│   ├── train.py               # Train the baseline model
│   └── benchmark.py           # Full benchmark: accuracy, latency, plots
├── colab_train.ipynb          # Notebook for training on Google Colab
└── requirements.txt
```

## Training

Training was done on Google Colab (T4 GPU, ~45 min). To retrain:

```bash
python scripts/train.py --epochs 200
```

Saves checkpoint to `checkpoints/baseline.pt` and history to `results/train_history.json`.

## Key findings from baseline analysis

- **layer4 holds 75% of all parameters** — the main target for compression
- **Hardest classes:** cat (88.3%) and dog (91.0%) — most likely to degrade under compression
- **Top confusion:** cat ↔ dog (60 and 52 errors respectively)
- **207 overconfident errors** (wrong prediction with >90% confidence)

## Next steps

- [ ] Pruning
- [ ] Quantization
- [ ] Combined pruning + quantization
