"""
Model metrics: parameters, FLOPs, size, inference latency.
"""

import time
import torch
import torch.nn as nn


def count_params(model: nn.Module) -> dict:
    total    = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


def count_flops(model: nn.Module, input_size=(1, 3, 32, 32)) -> dict:
    """MAC count via thop. Returns -1 if thop not installed."""
    try:
        from thop import profile
        dummy = torch.randn(*input_size)
        macs, _ = profile(model.cpu().eval(), inputs=(dummy,), verbose=False)
        return {"macs": int(macs), "macs_M": round(macs / 1e6, 2)}
    except ImportError:
        return {"macs": -1, "macs_M": -1}


def measure_latency(
    model: nn.Module,
    input_size=(1, 3, 32, 32),
    n_warmup: int = 20,
    n_runs: int = 200,
) -> dict:
    """Single-sample CPU inference latency in milliseconds."""
    model = model.cpu().eval()
    dummy = torch.randn(*input_size)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(dummy)
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(dummy)
            times.append((time.perf_counter() - t0) * 1000)
    t = torch.tensor(times)
    return {
        "latency_mean_ms": round(t.mean().item(), 3),
        "latency_std_ms":  round(t.std().item(), 3),
        "latency_p95_ms":  round(t.quantile(0.95).item(), 3),
    }


def model_size_mb(model: nn.Module) -> float:
    return round(
        sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 ** 2, 3
    )


def model_report(model: nn.Module, label: str = "") -> dict:
    """Aggregate all metrics into one dict."""
    report = {"label": label}
    report.update(count_params(model))
    report.update(count_flops(model))
    report.update(measure_latency(model))
    report["size_mb"] = model_size_mb(model)
    return report
