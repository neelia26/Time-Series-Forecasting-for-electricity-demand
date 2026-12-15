"""Overfit 10 training windows to check the wiring (shapes, mask, scaling).

Part B (model and training). The training MAE should fall close to zero; if it
does not, something is connected wrongly.
    python scripts/sanity_check.py --model transformer
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import WindowData, load_config, load_series  # noqa: E402
from src.models import build_model  # noqa: E402
from src.train import set_seed, train_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="transformer", choices=["transformer", "patchtst", "lstnet"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["training"].update({"max_epochs": 300, "patience": 300, "lr_patience": 300, "batch_size": 10})
    for section in ("transformer", "patchtst", "lstnet"):
        cfg[section]["dropout"] = 0.0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    series, _ = load_series(cfg, ROOT)
    data = WindowData(series, cfg, device)
    data.positions["tiny"] = data.positions["train"][::1600][:10]

    set_seed(0)
    model = build_model(args.model, cfg, data.n_features)
    enc, dec, y = data.batch(torch.as_tensor(data.positions["tiny"][:2]))
    print("encoder input", tuple(enc.shape), "| decoder input", tuple(dec.shape), "| target", tuple(y.shape))
    assert torch.all(dec[:, data.K:, 0] == 0), "future load in the decoder must be zero"
    assert torch.allclose(dec[:, :data.K], enc[:, -data.K:]), "decoder start must equal last known hours"

    history, _, best = train_model(model, data, cfg, seed=0, train_split="tiny", val_split="tiny",
                                   verbose=False)
    first, last = history["train_mae"].iloc[0], history["train_mae"].iloc[-1]
    print(f"training MAE on 10 windows: epoch 1 {first:.4f} -> epoch {len(history)} {last:.4f}"
          f" (best {best:.4f})")
    print("PASS" if best < 0.1 * first else "CHECK: loss did not fall enough")


if __name__ == "__main__":
    main()
