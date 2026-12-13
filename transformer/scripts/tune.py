"""Small hyperparameter search on the validation split only (never the test set).

Part B (model and training).
    python scripts/tune.py --max-epochs 20
Writes outputs/tuning/tuning_results.csv sorted by validation MAE (kWh).
Copy the best setting into configs/default.json before the final run.
"""
import argparse
import copy
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import WindowData, load_config, load_series  # noqa: E402
from src.evaluate import count_parameters, metrics  # noqa: E402
from src.models import build_model  # noqa: E402
from src.train import predict_scaled, set_seed, train_model  # noqa: E402

GRID = {
    "d_model": [32, 64, 128],
    "layers": [2, 3],
    "dropout": [0.1, 0.3],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base = load_config(args.config)
    base["training"]["max_epochs"] = args.max_epochs
    device = "cuda" if torch.cuda.is_available() else "cpu"
    series, _ = load_series(base, ROOT)
    data = WindowData(series, base, device)
    actual = data.targets_kwh("validation")
    out = ROOT / "outputs" / "tuning"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for d_model, layers, dropout in itertools.product(*GRID.values()):
        cfg = copy.deepcopy(base)
        cfg["transformer"].update({"d_model": d_model, "d_ff": 2 * d_model, "dropout": dropout,
                                   "n_encoder_layers": layers, "n_decoder_layers": layers})
        set_seed(args.seed)
        model = build_model("transformer", cfg, data.n_features)
        t0 = time.perf_counter()
        history, best_epoch, _ = train_model(model, data, cfg, args.seed, verbose=False)
        pred = data.scaler.inverse(predict_scaled(model, data, "validation").astype(np.float64))
        row = {"d_model": d_model, "layers": layers, "dropout": dropout, "params": count_parameters(model),
               "val_MAE_kWh": metrics(actual, pred)["MAE_kWh"], "best_epoch": best_epoch,
               "seconds": time.perf_counter() - t0}
        rows.append(row)
        print(row, flush=True)
        pd.DataFrame(rows).sort_values("val_MAE_kWh").to_csv(out / "tuning_results.csv", index=False)
    print(pd.DataFrame(rows).sort_values("val_MAE_kWh").to_string(index=False))


if __name__ == "__main__":
    main()
