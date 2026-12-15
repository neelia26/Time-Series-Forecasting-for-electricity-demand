"""Metrics, cost measurement and plots.

Part A (data and evaluation). Every model is scored the same way: forecasts
are converted back to kWh, then MAE, RMSE and MAPE are computed over all
test windows and all 96 horizon steps.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    nz = np.abs(actual) > 1e-8
    return {
        "MAE_kWh": float(np.abs(err).mean()),
        "RMSE_kWh": float(np.sqrt((err ** 2).mean())),
        "MAPE_%": float(np.mean(np.abs(err[nz] / actual[nz])) * 100),
    }


def mae_by_horizon(actual: np.ndarray, pred: np.ndarray, block: int = 24) -> dict:
    """MAE for hours 1-24, 25-48, ... of the forecast."""
    err = np.abs(pred - actual)
    out = {}
    for start in range(0, actual.shape[1], block):
        out[f"h{start + 1}-{start + block}"] = float(err[:, start:start + block].mean())
    return out


def improvement(model_mae: float, baseline_mae: float) -> float:
    return (baseline_mae - model_mae) / baseline_mae * 100


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(path: Path) -> float:
    return path.stat().st_size / 2 ** 20


@contextmanager
def timer(result: dict, key: str, device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    yield
    if device == "cuda":
        torch.cuda.synchronize()
    result[key] = time.perf_counter() - t0


def reset_peak_memory(device: str):
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mb(device: str) -> float:
    return torch.cuda.max_memory_allocated() / 2 ** 20 if device == "cuda" else float("nan")


def peak_process_ram_mb() -> float:
    """Peak resident memory of this Python process so far (CPU RAM)."""
    import psutil
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)                     # Windows
    if peak is None:
        import resource                                         # Linux / macOS
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return ru / 1024 if ru < 2 ** 40 else ru / 2 ** 20
    return peak / 2 ** 20


def predictions_frame(times: pd.DatetimeIndex, actual: np.ndarray, pred: np.ndarray,
                      naive: np.ndarray) -> pd.DataFrame:
    """Long table: one row per window and horizon step (for the team comparison)."""
    n, H = actual.shape
    stamps = (times.to_numpy()[:, None] + np.arange(H) * np.timedelta64(1, "h")).ravel()
    return pd.DataFrame({
        "window": np.repeat(np.arange(n), H),
        "step": np.tile(np.arange(1, H + 1), n),
        "timestamp": stamps,
        "actual_kwh": actual.ravel(),
        "forecast_kwh": pred.ravel(),
        "seasonal_naive_kwh": naive.ravel(),
    })


def plot_history(history: pd.DataFrame, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(history["epoch"], history["train_mae"], label="training")
    ax.plot(history["epoch"], history["val_mae"], label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("MAE (scaled)"); ax.set_title(title)
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_forecasts(frame: pd.DataFrame, path: Path, title: str, windows=(0, 15, 30, 45)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    windows = [w for w in windows if w in set(frame["window"])]
    fig, axes = plt.subplots(len(windows), 1, figsize=(9, 2.4 * len(windows)), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, w in zip(axes, windows):
        f = frame[frame["window"] == w]
        ax.plot(f["timestamp"], f["actual_kwh"] / 1000, label="actual", color="black", lw=1.4)
        ax.plot(f["timestamp"], f["forecast_kwh"] / 1000, label="model", lw=1.2)
        ax.plot(f["timestamp"], f["seasonal_naive_kwh"] / 1000, label="seasonal naive", lw=1, ls="--")
        ax.set_ylabel("MWh"); ax.grid(alpha=0.3)
    axes[0].legend(ncol=3, fontsize=8); axes[0].set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_horizon(rows: dict[str, np.ndarray], path: Path):
    """MAE by forecast step for each model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for name, curve in rows.items():
        ax.plot(np.arange(1, len(curve) + 1), curve / 1000, label=name)
    ax.set_xlabel("hours ahead"); ax.set_ylabel("MAE (MWh)"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
