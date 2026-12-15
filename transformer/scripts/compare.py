"""Collect every finished run into one accuracy-and-cost table.

Part A (data and evaluation).
    python scripts/compare.py
Writes outputs/comparison.csv (mean ± std over seeds). The team can append
the ANN, LSTM and TTM rows with the same columns.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["MAE_kWh", "RMSE_kWh", "MAPE_%", "MAE_improvement_vs_naive_%", "params", "model_file_MB",
        "train_seconds", "inference_ms_per_window", "peak_train_memory_MB", "peak_inference_memory_MB",
        "peak_process_RAM_MB", "best_epoch"]
NAMES = {"lstnet": "LSTNet (load only)", "transformer": "Transformer (load only)", "patchtst": "PatchTST (load only)",
         "ablation_calendar": "Transformer + calendar features", "ablation_dst_fix": "Transformer, DST-fixed data"}


def fmt(series: pd.Series) -> str:
    if len(series) == 1 or series.std(ddof=1) == 0:
        return f"{series.iloc[0]:,.2f}"
    return f"{series.mean():,.2f} ± {series.std(ddof=1):,.2f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for folder, name in NAMES.items():
        path = ROOT / "outputs" / folder / "results_per_seed.csv"
        if not path.exists():
            continue
        res = pd.read_csv(path)
        summary = json.loads((ROOT / "outputs" / folder / "summary.json").read_text())
        if not rows or folder == "ablation_dst_fix":
            naive = summary["seasonal_naive_test"]
            label = "Seasonal naive" + (", DST-fixed data" if summary["dst_fix"] else "")
            rows.append({"model": label, "seeds": "-", "MAE_kWh": f"{naive['MAE_kWh']:,.2f}",
                         "RMSE_kWh": f"{naive['RMSE_kWh']:,.2f}", "MAPE_%": f"{naive['MAPE_%']:,.2f}"})
        rows.append({"model": name, "seeds": len(res), **{c: fmt(res[c]) for c in COLS if c in res}})
    table = pd.DataFrame(rows).fillna("-")
    table.to_csv(ROOT / "outputs" / "comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
