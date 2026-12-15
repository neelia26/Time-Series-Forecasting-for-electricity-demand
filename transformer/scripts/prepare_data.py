"""Check the data pipeline and write a data report.

Part A (data and evaluation).
    python scripts/prepare_data.py
    python scripts/prepare_data.py --team-data <repo>/electricity_processed_data
The second form also checks that our windows match the team repository's.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import WindowData, load_config, load_series  # noqa: E402
from src.evaluate import metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    ap.add_argument("--team-data", default=None, help="team repo electricity_processed_data folder")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = ROOT / "outputs" / "data"
    out.mkdir(parents=True, exist_ok=True)

    series, dst = load_series(cfg, ROOT)
    data = WindowData(series, cfg)
    if not dst.empty:
        dst.to_csv(out / "dst_fixes.csv", index=False)
        print("Daylight-saving hours repaired:\n", dst.round(0).to_string(index=False))

    report = {"hours": len(series), "start": str(series.index[0]), "end": str(series.index[-1]),
              "dst_fix": cfg["data"]["dst_fix"], "min_kwh": float(series.min()),
              "max_kwh": float(series.max()),
              "scaler": {"mean": data.scaler.mean, "std": data.scaler.std, "fitted_on": "training period"}}
    for split, pos in data.positions.items():
        t = data.index[pos]
        report[split] = {"windows": int(len(pos)), "first_target": str(t[0]), "last_target": str(t[-1])}
        print(f"{split:<10} {len(pos):>6} windows, targets {t[0]} ... {t[-1]}")

    for split in ("validation", "test"):
        m = metrics(data.targets_kwh(split), data.seasonal_naive_kwh(split))
        report[split]["seasonal_naive"] = m
        print(f"seasonal naive on {split}: " + ", ".join(f"{k} {v:,.2f}" for k, v in m.items()))

    if args.team_data:
        team = Path(args.team_data)
        cfg_raw = json.loads(json.dumps(cfg)); cfg_raw["data"]["dst_fix"] = False
        raw_series, _ = load_series(cfg_raw, ROOT)
        raw_data = WindowData(raw_series, cfg_raw)
        checks = {}
        for split in ("train", "validation", "test"):
            meta = pd.read_csv(team / split / "window_metadata.csv")
            y_team = pd.read_csv(team / split / "y_raw.csv").to_numpy()
            same_pos = np.array_equal(meta["target_position"].to_numpy(), raw_data.positions[split])
            same_y = np.allclose(y_team, raw_data.targets_kwh(split), rtol=1e-5)
            checks[split] = {"same_windows": bool(same_pos), "same_targets_before_dst_fix": bool(same_y)}
            print(f"team check {split}: windows match={same_pos}, targets match={same_y}")
        report["team_repository_check"] = checks

    (out / "data_report.json").write_text(json.dumps(report, indent=2))
    print(f"Report written to {out / 'data_report.json'}")


if __name__ == "__main__":
    main()
