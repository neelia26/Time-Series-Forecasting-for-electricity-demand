"""Train, time and score a model over several seeds.

Part B (model and training).
    python scripts/run_experiment.py --model transformer
    python scripts/run_experiment.py --model patchtst --seeds 42
Results go to outputs/<model>/ : per-seed metrics, predictions, loss curves,
forecast plots, and summary.json / summary.csv (mean and std over seeds).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import WindowData, load_config, load_series  # noqa: E402
from src.evaluate import (count_parameters, improvement, mae_by_horizon, metrics, model_size_mb,  # noqa: E402
                          peak_memory_mb, peak_process_ram_mb, plot_forecasts, plot_history, plot_horizon,
                          predictions_frame, reset_peak_memory, timer)
from src.models import build_model  # noqa: E402
from src.train import predict_scaled, set_seed, train_model  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="transformer", choices=["transformer", "patchtst", "lstnet"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_epochs:
        cfg["training"]["max_epochs"] = args.max_epochs
    seeds = args.seeds or cfg["seeds"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out) if args.out else ROOT / "outputs" / args.model
    out.mkdir(parents=True, exist_ok=True)

    series, _ = load_series(cfg, ROOT)
    data = WindowData(series, cfg, device)
    actual = data.targets_kwh("test")
    naive = data.seasonal_naive_kwh("test")
    naive_m = metrics(actual, naive)
    print(f"device {device} | train {len(data.positions['train'])} | val {len(data.positions['validation'])}"
          f" | test {len(data.positions['test'])} windows")
    print("seasonal naive (test):", {k: round(v, 2) for k, v in naive_m.items()})

    rows, curves = [], {}
    for seed in seeds:
        print(f"\n== {args.model}, seed {seed} ==")
        set_seed(seed)
        model = build_model(args.model, cfg, data.n_features)
        sd = out / f"seed_{seed}"
        sd.mkdir(exist_ok=True)
        cost = {"params": count_parameters(model)}

        reset_peak_memory(device)
        with timer(cost, "train_seconds", device):
            history, best_epoch, best_val = train_model(model, data, cfg, seed)
        cost["peak_train_memory_MB"] = peak_memory_mb(device)
        torch.save(model.state_dict(), sd / "model.pt")
        cost["model_file_MB"] = model_size_mb(sd / "model.pt")

        amp = cfg["training"]["mixed_precision"]
        predict_scaled(model, data, "test", amp=amp)                         # warm-up
        reset_peak_memory(device)
        with timer(cost, "inference_seconds", device):
            pred_scaled = predict_scaled(model, data, "test", amp=amp)
        cost["peak_inference_memory_MB"] = peak_memory_mb(device)
        cost["peak_process_RAM_MB"] = peak_process_ram_mb()
        cost["inference_ms_per_window"] = cost["inference_seconds"] / len(actual) * 1000

        pred = data.scaler.inverse(pred_scaled.astype(np.float64))
        val_pred = data.scaler.inverse(predict_scaled(model, data, "validation", amp=amp).astype(np.float64))
        m = metrics(actual, pred)
        row = {"model": args.model, "seed": seed, **m,
               "val_MAE_kWh": metrics(data.targets_kwh("validation"), val_pred)["MAE_kWh"],
               "MAE_improvement_vs_naive_%": improvement(m["MAE_kWh"], naive_m["MAE_kWh"]),
               "best_epoch": best_epoch, "epochs_run": int(history["epoch"].max()), **cost,
               **{f"MAE_{k}": v for k, v in mae_by_horizon(actual, pred).items()}}
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

        history.to_csv(sd / "history.csv", index=False)
        frame = predictions_frame(data.target_times("test"), actual, pred, naive)
        frame.to_csv(sd / "test_predictions.csv", index=False)
        (sd / "metrics.json").write_text(json.dumps(row, indent=2))
        plot_history(history, sd / "loss_curve.png", f"{args.model} (seed {seed})")
        plot_forecasts(frame, sd / "test_forecasts.png", f"{args.model} vs seasonal naive, test windows")
        curves[f"{args.model} seed {seed}"] = np.abs(pred - actual).mean(0)

    res = pd.DataFrame(rows)
    res.to_csv(out / "results_per_seed.csv", index=False)
    numeric = res.drop(columns=["model", "seed"])
    summary = {"model": args.model, "seeds": seeds, "device": device,
               "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
               "dst_fix": cfg["data"]["dst_fix"], "config": cfg,
               "seasonal_naive_test": naive_m,
               "mean": numeric.mean().to_dict(), "std": numeric.std(ddof=1).fillna(0).to_dict()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    table = pd.DataFrame([{"model": "Seasonal naive", **{k: f"{v:,.2f}" for k, v in naive_m.items()}}] + [
        {"model": args.model, **{k: f"{res[k].mean():,.2f} ± {res[k].std(ddof=1) if len(res) > 1 else 0:,.2f}"
                                 for k in ["MAE_kWh", "RMSE_kWh", "MAPE_%"]}}])
    table.to_csv(out / "summary.csv", index=False)
    curves["seasonal naive"] = np.abs(naive - actual).mean(0)
    plot_horizon(curves, out / "mae_by_horizon.png")
    print("\n" + table.to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
