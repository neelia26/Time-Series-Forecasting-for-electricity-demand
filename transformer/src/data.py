"""Data pipeline: hourly series -> daylight-saving fix -> calendar features -> windows.

Part A (data and evaluation). The windows reproduce the team repository's
preprocessing exactly: 512 input hours, 96 forecast hours, training targets
inside 2012-2013 (stride 1), validation targets inside January-June 2014 and
test targets inside July-December 2014 (stride 96, starting at midnight).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Portuguese public holidays 2012-2014 (2013-2014 exclude the four holidays
# suspended by the government: Corpus Christi, 5 Oct, 1 Nov, 1 Dec).
PT_HOLIDAYS = pd.to_datetime([
    "2012-01-01", "2012-04-06", "2012-04-08", "2012-04-25", "2012-05-01", "2012-06-07", "2012-06-10",
    "2012-08-15", "2012-10-05", "2012-11-01", "2012-12-01", "2012-12-08", "2012-12-25",
    "2013-01-01", "2013-03-29", "2013-03-31", "2013-04-25", "2013-05-01", "2013-06-10", "2013-08-15",
    "2013-12-08", "2013-12-25",
    "2014-01-01", "2014-04-18", "2014-04-20", "2014-04-25", "2014-05-01", "2014-06-10", "2014-08-15",
    "2014-12-08", "2014-12-25",
])

CALENDAR_NAMES = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
                  "month_sin", "month_cos", "is_weekend", "is_holiday"]


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def last_sunday(year: int, month: int) -> pd.Timestamp:
    last_day = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last_day - pd.Timedelta(days=(last_day.weekday() + 1) % 7)


def fix_dst(series: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """Repair the two hours distorted on each daylight-saving Sunday.

    The source records the missing March hour as zeros and the repeated
    October hour as double consumption. Because the source timestamps mark the
    end of each 15-minute interval, the distortion spreads over the hourly
    labels 00:00 and 01:00. Each is replaced with the mean of the same hour one
    week before and one week after (a seasonal interpolation).
    """
    fixed = series.copy()
    rows = []
    for year in sorted(set(series.index.year)):
        for month in (3, 10):
            day = last_sunday(year, month)
            for hour in (0, 1):
                t = day + pd.Timedelta(hours=hour)
                before, after = t - pd.Timedelta(days=7), t + pd.Timedelta(days=7)
                if t not in series.index or before not in series.index or after not in series.index:
                    continue
                new = (series[before] + series[after]) / 2
                rows.append({"timestamp": t, "type": "spring" if month == 3 else "autumn",
                             "original_kwh": float(series[t]), "fixed_kwh": float(new)})
                fixed[t] = new
    return fixed, pd.DataFrame(rows)


def load_series(cfg: dict, root: Path) -> tuple[pd.Series, pd.DataFrame]:
    d = cfg["data"]
    path = root / d["csv"]
    if not path.exists():
        # Inside the team repository: use the team's own processed data.
        team = root.parent / "electricity_processed_data" / "hourly_demand.csv"
        if not team.exists():
            raise FileNotFoundError(f"Cannot find {path} or {team}")
        path = team
    s = pd.read_csv(path, index_col=0, parse_dates=True)[d["column"]].astype("float64")
    expected = pd.date_range(s.index[0], s.index[-1], freq="h")
    if not s.index.equals(expected) or s.isna().any():
        raise ValueError("The hourly series must be complete and regular.")
    report = pd.DataFrame()
    if d["dst_fix"]:
        s, report = fix_dst(s)
    return s, report


def calendar_features(index: pd.DatetimeIndex) -> np.ndarray:
    """Eight calendar features per hour; all known in advance for future hours."""
    h, w, m = index.hour.to_numpy(), index.dayofweek.to_numpy(), index.month.to_numpy() - 1
    return np.stack([
        np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
        np.sin(2 * np.pi * w / 7), np.cos(2 * np.pi * w / 7),
        np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12),
        (w >= 5).astype(float), index.normalize().isin(PT_HOLIDAYS).astype(float),
    ], axis=1).astype(np.float32)


def split_positions(index: pd.DatetimeIndex, cfg: dict) -> dict[str, np.ndarray]:
    """Target start positions for each split (same rule as the team repository)."""
    d = cfg["data"]
    L, H = d["input_hours"], d["horizon"]
    train_end = index.get_loc(pd.Timestamp(d["train_end"])) + 1          # exclusive
    val_end = index.get_loc(pd.Timestamp(d["validation_end"])) + 1
    test_end = len(index)

    def make(start, end, stride):
        start = max(start, L)
        return np.arange(start, end - H + 1, stride)

    return {"train": make(L, train_end, d["train_stride"]),
            "validation": make(train_end, val_end, d["eval_stride"]),
            "test": make(val_end, test_end, d["eval_stride"])}


@dataclass
class Scaler:
    mean: float
    std: float

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, z):
        return z * self.std + self.mean


class WindowData:
    """Holds the whole feature matrix on the device and cuts batches by index.

    Every hour t has 1 feature (scaled load) or, with "use_calendar", 9
    features (scaled load + 8 calendar features).
    For a target start p:
      encoder input  = features[p-L : p]                        (L, F)
      decoder input  = features[p-K : p] then, for p..p+H-1,
                       load set to 0 (and the real calendar)    (K+H, F)
      target         = scaled load[p : p+H]                     (H,)
    """

    def __init__(self, series: pd.Series, cfg: dict, device: str = "cpu"):
        d = cfg["data"]
        self.L, self.H, self.K = d["input_hours"], d["horizon"], d["decoder_known_hours"]
        self.index = series.index
        self.raw = series.to_numpy(np.float64)
        self.positions = split_positions(series.index, cfg)
        train_hours = self.raw[: self.positions["train"][-1] + self.H]
        self.scaler = Scaler(float(train_hours.mean()), float(train_hours.std()))
        load = self.scaler.transform(self.raw).astype(np.float32)
        feats = load[:, None]
        if d.get("use_calendar", False):
            feats = np.concatenate([feats, calendar_features(series.index)], axis=1)
        self.device = device
        self.features = torch.tensor(feats, device=device)                  # (T, 9)
        self._enc_off = torch.arange(-self.L, 0, device=device)
        self._dec_off = torch.arange(-self.K, self.H, device=device)
        self._tgt_off = torch.arange(0, self.H, device=device)
        self.seasonal_lag = d["seasonal_lag"]

    @property
    def n_features(self) -> int:
        return self.features.shape[1]

    def batch(self, pos: torch.Tensor):
        pos = pos.to(self.device)
        enc = self.features[pos[:, None] + self._enc_off]
        dec = self.features[pos[:, None] + self._dec_off].clone()
        dec[:, self.K:, 0] = 0.0                                         # future load unknown
        y = self.features[pos[:, None] + self._tgt_off, 0]
        return enc, dec, y

    def batches(self, split: str, batch_size: int, shuffle: bool = False, generator=None):
        pos = torch.as_tensor(self.positions[split])
        if shuffle:
            pos = pos[torch.randperm(len(pos), generator=generator)]
        for i in range(0, len(pos), batch_size):
            yield self.batch(pos[i: i + batch_size])

    def targets_kwh(self, split: str) -> np.ndarray:
        p = self.positions[split]
        return self.raw[p[:, None] + np.arange(self.H)]

    def seasonal_naive_kwh(self, split: str) -> np.ndarray:
        p = self.positions[split]
        return self.raw[p[:, None] + np.arange(self.H) - self.seasonal_lag]

    def target_times(self, split: str) -> pd.DatetimeIndex:
        return self.index[self.positions[split]]
