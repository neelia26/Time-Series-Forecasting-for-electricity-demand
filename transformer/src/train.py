"""Training loop with early stopping.

Part B (model and training). AdamW + MAE (L1) loss, gradient clipping,
learning rate halved on validation plateaus, early stopping that restores the
best weights, optional mixed precision on the GPU.
"""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import WindowData


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _autocast(device: str, enabled: bool):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled and device == "cuda")


@torch.no_grad()
def predict_scaled(model, data: WindowData, split: str, batch_size: int = 64, amp: bool = True):
    model.eval()
    outs = []
    for enc, dec, _ in data.batches(split, batch_size):
        with _autocast(data.device, amp):
            outs.append(model(enc, dec).float())
    return torch.cat(outs).cpu().numpy()


@torch.no_grad()
def evaluate_loss(model, data: WindowData, split: str, batch_size: int = 64, amp: bool = True) -> float:
    model.eval()
    total, n = 0.0, 0
    for enc, dec, y in data.batches(split, batch_size):
        with _autocast(data.device, amp):
            pred = model(enc, dec).float()
        total += (pred - y).abs().sum().item()
        n += y.numel()
    return total / n


def train_model(model: nn.Module, data: WindowData, cfg: dict, seed: int,
                train_split: str = "train", val_split: str = "validation", verbose: bool = True):
    t = cfg["training"]
    device, amp = data.device, t["mixed_precision"]
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=t["lr_factor"],
                                                       patience=t["lr_patience"], min_lr=t["min_lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device == "cuda")
    loss_fn = nn.L1Loss()
    gen = torch.Generator().manual_seed(seed)

    best, best_state, best_epoch, wait, rows = float("inf"), None, 0, 0, []
    for epoch in range(1, t["max_epochs"] + 1):
        model.train()
        t0, total, n = time.perf_counter(), 0.0, 0
        for enc, dec, y in data.batches(train_split, t["batch_size"], shuffle=True, generator=gen):
            opt.zero_grad(set_to_none=True)
            with _autocast(device, amp):
                loss = loss_fn(model(enc, dec).float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y); n += len(y)
        val = evaluate_loss(model, data, val_split, amp=amp)
        sched.step(val)
        rows.append({"epoch": epoch, "train_mae": total / n, "val_mae": val,
                     "lr": opt.param_groups[0]["lr"], "seconds": time.perf_counter() - t0})
        if verbose:
            print(f"  epoch {epoch:3d}  train {total / n:.4f}  val {val:.4f}  "
                  f"lr {opt.param_groups[0]['lr']:.1e}  {rows[-1]['seconds']:.1f}s", flush=True)
        if val < best - 1e-6:
            best, best_state, best_epoch, wait = val, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= t["patience"]:
                break
    model.load_state_dict(best_state)
    return pd.DataFrame(rows), best_epoch, best
