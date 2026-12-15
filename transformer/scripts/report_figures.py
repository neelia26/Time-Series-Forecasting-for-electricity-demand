"""Report figures and an extended metrics table for all models.

Evaluation. Reads the saved test predictions of every finished run (no
retraining) and writes report-ready figures to outputs/report/:

    fig1_accuracy.png           MAE, RMSE and MAPE per model (mean ± std over seeds)
    fig2_mae_by_horizon.png     MAE for each of the 96 hours ahead
    fig3_forecast_examples.png  actual vs forecast on three test windows
    fig4_error_distribution.png per-window MAE spread across the 46 test windows
    fig5_error_by_hour.png      MAE by hour of the day
    fig6_parity.png             forecast vs actual scatter, one panel per model
    fig7_learning_curves.png    validation MAE per epoch
    fig8_accuracy_vs_cost.png   MAE against parameters and training time
    fig9_error_heatmap.png      MAE by weekday and hour of the day, per model
    metrics_extended.csv / .md  MAE, RMSE, MAPE, sMAPE, bias, R², RSE, CORR, MASE
    <model>_example_forecast.png  one typical test window, model vs naive (per report section)
    <model>_window_mae.png        MAE of each of the 46 test windows, model vs naive
    windows_vs_naive.csv          how many test windows each model beats naive in

    python scripts/report_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "report"

# Chronological order (the model timeline). Colours: validated categorical slots
# 1-3 (colour-blind safe as a set); the baseline is neutral grey and dashed.
MODELS = [("lstnet", "LSTNet (2018)", "#257de0"),
          ("transformer", "Transformer (2022)", "#f47230"),
          ("patchtst", "PatchTST (2023)", "#00b894")]
NAIVE = ("Seasonal naive", "#8c8c8c")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 100, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_runs():
    runs = []
    for folder, label, color in MODELS:
        d = ROOT / "outputs" / folder
        if not (d / "results_per_seed.csv").exists():
            continue
        res = pd.read_csv(d / "results_per_seed.csv")
        preds = {s: pd.read_csv(d / f"seed_{s}" / "test_predictions.csv", parse_dates=["timestamp"])
                 for s in res["seed"]}
        hist = {s: pd.read_csv(d / f"seed_{s}" / "history.csv") for s in res["seed"]}
        # Representative seed = the one with the median test MAE (no ensembling).
        med = res.iloc[(res["MAE_kWh"] - res["MAE_kWh"].median()).abs().argsort().iloc[0]]["seed"]
        runs.append({"key": folder, "label": label, "color": color, "res": res, "preds": preds,
                     "hist": hist, "seed": int(med), "frame": preds[int(med)]})
    if not runs:
        sys.exit("No finished runs in outputs/. Run scripts/run_experiment.py first.")
    return runs


def as_matrix(frame, col):
    return frame.pivot(index="window", columns="step", values=col).to_numpy()


def extended_metrics(frame, train_mae_naive):
    a, f = frame["actual_kwh"].to_numpy(), frame["forecast_kwh"].to_numpy()
    e = f - a
    A, F = as_matrix(frame, "actual_kwh"), as_matrix(frame, "forecast_kwh")
    corr = np.mean([np.corrcoef(A[i], F[i])[0, 1] for i in range(len(A))])
    return {
        "MAE_kWh": np.abs(e).mean(),
        "RMSE_kWh": np.sqrt((e ** 2).mean()),
        "MAPE_%": 100 * np.mean(np.abs(e) / np.abs(a)),
        "sMAPE_%": 100 * np.mean(2 * np.abs(e) / (np.abs(a) + np.abs(f))),
        "bias_kWh": e.mean(),                                     # > 0: over-forecast
        "R2": 1 - (e ** 2).sum() / ((a - a.mean()) ** 2).sum(),
        "RSE": np.sqrt((e ** 2).sum()) / np.sqrt(((a - a.mean()) ** 2).sum()),   # LSTNet paper
        "CORR": corr,                                              # mean per-window correlation
        "MASE": np.abs(e).mean() / train_mae_naive,
    }


def fmt(col, v):
    if col.endswith("kWh"):
        return f"{v:,.0f}"
    if col.endswith("%"):
        return f"{v:.2f}"
    return f"{v:.4f}" if col in ("R2", "CORR", "RSE") else f"{v:.3f}"


def naive_frame(runs):
    f = runs[0]["frame"][["window", "step", "timestamp", "actual_kwh", "seasonal_naive_kwh"]].copy()
    return f.rename(columns={"seasonal_naive_kwh": "forecast_kwh"})


def metrics_table(runs):
    # MASE scale: in-sample MAE of the weekly seasonal naive on the training years.
    path = ROOT / "data" / "raw" / "hourly_demand.csv"
    if not path.exists():                       # inside the team repository
        path = ROOT.parent / "electricity_processed_data" / "hourly_demand.csv"
    series = pd.read_csv(path, parse_dates=["timestamp"])
    tr = series[series["timestamp"] <= "2013-12-31 23:00:00"]["total_load_kwh"].to_numpy()
    scale = np.abs(tr[168:] - tr[:-168]).mean()

    rows = [{"model": NAIVE[0], "seeds": "-", **extended_metrics(naive_frame(runs), scale)}]
    for r in runs:
        per = pd.DataFrame([extended_metrics(r["preds"][s], scale) for s in r["preds"]])
        rows.append({"model": r["label"], "seeds": len(per),
                     **{c: f"{fmt(c, per[c].mean())} ± {fmt(c, per[c].std(ddof=1))}" for c in per}})
    table = pd.DataFrame(rows)
    for c in table.columns[2:]:
        table[c] = table[c].map(lambda v, c=c: v if isinstance(v, str) else fmt(c, v))
    table.to_csv(OUT / "metrics_extended.csv", index=False)
    md = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    (OUT / "metrics_extended.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return table


def fig_accuracy(runs, naive_m):
    metrics = [("MAE_kWh", "MAE (MWh)", 1000), ("RMSE_kWh", "RMSE (MWh)", 1000), ("MAPE_%", "MAPE (%)", 1)]
    labels = [NAIVE[0]] + [r["label"] for r in runs]
    colors = [NAIVE[1]] + [r["color"] for r in runs]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (col, name, div) in zip(axes, metrics):
        means = [naive_m[col] / div] + [r["res"][col].mean() / div for r in runs]
        stds = [0] + [r["res"][col].std(ddof=1) / div for r in runs]
        y = np.arange(len(labels))[::-1]
        ax.barh(y, means, xerr=stds, color=colors, height=0.6, edgecolor="white", linewidth=2,
                error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        for yi, m, s in zip(y, means, stds):
            ax.text(m + s + max(means) * 0.02, yi, f"{m:,.2f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, labels if ax is axes[0] else [""] * len(labels))
        ax.set_xlim(0, max(means) * 1.25); ax.set_title(name); ax.grid(axis="y", visible=False)
    fig.suptitle("Test accuracy, July–December 2014 (46 windows × 96 h; bars = mean, whiskers = ±1 std over 3 seeds)",
                 fontsize=9, color=INK2, y=0.02)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "fig1_accuracy.png"); plt.close(fig)


def fig_horizon(runs):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    steps = np.arange(1, 97)
    nf = naive_frame(runs)
    nv = np.abs(as_matrix(nf, "forecast_kwh") - as_matrix(nf, "actual_kwh")).mean(0) / 1000
    ax.plot(steps, nv, color=NAIVE[1], ls="--", lw=1.5, label=NAIVE[0])
    for r in runs:
        per_seed = np.stack([np.abs(as_matrix(p, "forecast_kwh") - as_matrix(p, "actual_kwh")).mean(0)
                             for p in r["preds"].values()]) / 1000
        m = per_seed.mean(0)
        ax.plot(steps, m, color=r["color"], label=r["label"])
        ax.fill_between(steps, per_seed.min(0), per_seed.max(0), color=r["color"], alpha=0.12, lw=0)
    for x in (24, 48, 72):
        ax.axvline(x, color=GRID, lw=1, zorder=0)
    ax.set_xlim(1, 96); ax.set_xticks([1, 24, 48, 72, 96])
    ax.set_xlabel("hours ahead"); ax.set_ylabel("MAE (MWh)")
    ax.set_title("Error by forecast horizon (line = mean of 3 seeds, band = seed range)")
    ax.legend(loc="upper left", ncol=4, fontsize=8, bbox_to_anchor=(0, 1.02))
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    fig.tight_layout(); fig.savefig(OUT / "fig2_mae_by_horizon.png"); plt.close(fig)


def fig_examples(runs, windows=(3, 20, 40)):
    fig, axes = plt.subplots(len(windows), 1, figsize=(10, 2.5 * len(windows)), sharey=True)
    for ax, w in zip(axes, windows):
        base = runs[0]["frame"][runs[0]["frame"]["window"] == w]
        t = base["timestamp"]
        ax.plot(t, base["actual_kwh"] / 1000, color=INK, lw=2.2, label="Actual")
        ax.plot(t, base["seasonal_naive_kwh"] / 1000, color=NAIVE[1], lw=1.3, ls="--", label=NAIVE[0])
        for r in runs:
            f = r["frame"][r["frame"]["window"] == w]
            ax.plot(t, f["forecast_kwh"].to_numpy() / 1000, color=r["color"], lw=1.4, label=r["label"])
        ax.set_ylabel("Load (MWh)")
        ax.set_title(f"Test window {w + 1}: {t.iloc[0]:%a %d %b %Y} – {t.iloc[-1]:%a %d %b}", loc="left",
                     fontsize=9)
    axes[0].legend(ncol=5, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.15))
    fig.tight_layout(); fig.savefig(OUT / "fig3_forecast_examples.png"); plt.close(fig)


def fig_distribution(runs):
    nf = naive_frame(runs)
    data = [np.abs(as_matrix(nf, "forecast_kwh") - as_matrix(nf, "actual_kwh")).mean(1) / 1000]
    labels, colors = [NAIVE[0]], [NAIVE[1]]
    for r in runs:
        data.append(np.abs(as_matrix(r["frame"], "forecast_kwh") - as_matrix(r["frame"], "actual_kwh")).mean(1) / 1000)
        labels.append(r["label"]); colors.append(r["color"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": INK2},
                    capprops={"color": INK2}, boxprops={"lw": 0})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for i, (d, c) in enumerate(zip(data, colors), start=1):
        ax.scatter(d, i + rng.uniform(-0.15, 0.15, len(d)), s=14, color=c, edgecolor="white", lw=0.6, zorder=3)
        ax.text(np.median(d), i + 0.36, f"median {np.median(d):.1f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(1, len(labels) + 1), labels)
    ax.set_xlabel("MAE of one 96-hour test window (MWh)")
    ax.set_title("Error spread across the 46 test windows (median-MAE seed; dots = windows)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "fig4_error_distribution.png"); plt.close(fig)


def fig_hour(runs):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    nf = naive_frame(runs)
    g = (nf["forecast_kwh"] - nf["actual_kwh"]).abs().groupby(nf["timestamp"].dt.hour).mean() / 1000
    ax.plot(g.index, g.values, color=NAIVE[1], ls="--", lw=1.5, label=NAIVE[0])
    for r in runs:
        f = r["frame"]
        g = (f["forecast_kwh"] - f["actual_kwh"]).abs().groupby(f["timestamp"].dt.hour).mean() / 1000
        ax.plot(g.index, g.values, color=r["color"], marker="o", ms=4, label=r["label"])
    ax.set_xticks(range(0, 24, 2)); ax.set_xlim(-0.5, 23.5)
    ax.set_xlabel("hour of the day"); ax.set_ylabel("MAE (MWh)")
    ax.set_title("Error by hour of the day (test period, median-MAE seed)")
    ax.legend(ncol=2, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig5_error_by_hour.png"); plt.close(fig)


def fig_parity(runs):
    fig, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 3.6), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, runs):
        a, f = r["frame"]["actual_kwh"] / 1000, r["frame"]["forecast_kwh"] / 1000
        lo, hi = min(a.min(), f.min()), max(a.max(), f.max())
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        ax.scatter(a, f, s=4, color=r["color"], alpha=0.35, lw=0)
        r2 = 1 - ((f - a) ** 2).sum() / ((a - a.mean()) ** 2).sum()
        ax.text(0.04, 0.94, f"R² = {r2:.3f}", transform=ax.transAxes, fontsize=8.5, va="top")
        ax.set_title(r["label"]); ax.set_xlabel("actual (MWh)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("forecast (MWh)")
    fig.tight_layout(); fig.savefig(OUT / "fig6_parity.png"); plt.close(fig)


def fig_learning(runs):
    fig, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, runs):
        for s, h in r["hist"].items():
            ax.plot(h["epoch"], h["val_mae"], color=r["color"], lw=1.6, alpha=1 if s == r["seed"] else 0.4)
            ax.plot(h["epoch"], h["train_mae"], color=r["color"], lw=1, ls=":", alpha=1 if s == r["seed"] else 0.4)
            b = h["val_mae"].idxmin()
            ax.scatter(h.loc[b, "epoch"], h.loc[b, "val_mae"], s=36, color=r["color"], edgecolor="white", lw=1.5, zorder=3)
        ax.set_title(r["label"]); ax.set_xlabel("epoch")
    axes[0].set_ylabel("MAE (standardised)")
    axes[0].plot([], [], color=INK2, lw=1.6, label="validation")
    axes[0].plot([], [], color=INK2, lw=1, ls=":", label="training")
    axes[0].scatter([], [], s=36, color=INK2, label="best epoch (weights kept)")
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Learning curves, 3 seeds each (early stopping restores the best epoch)", fontsize=9, color=INK2, y=0.02)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT / "fig7_learning_curves.png"); plt.close(fig)


def fig_cost(runs):
    specs = [("params", "trainable parameters (log scale)", True),
             ("train_seconds", "training time (s)", False),
             ("inference_ms_per_window", "inference time (ms per window)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (col, name, log) in zip(axes, specs):
        for r in runs:
            x, y = r["res"][col].mean(), r["res"]["MAE_kWh"].mean() / 1000
            ax.errorbar(x, y, yerr=r["res"]["MAE_kWh"].std(ddof=1) / 1000,
                        xerr=r["res"][col].std(ddof=1) if len(r["res"]) > 1 else 0,
                        fmt="o", ms=9, color=r["color"], mec="white", mew=1.5, ecolor=r["color"], elinewidth=1)
            ax.annotate(r["label"].split(" (")[0], (x, y), xytext=(7, 6), textcoords="offset points", fontsize=8)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(name)
    axes[0].set_ylabel("test MAE (MWh)")
    fig.suptitle("Accuracy against cost (lower-left is better; RTX 3050 Laptop GPU)", fontsize=9, color=INK2, y=0.02)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT / "fig8_accuracy_vs_cost.png"); plt.close(fig)


def fig_heatmap(runs):
    frames = [(NAIVE[0], naive_frame(runs))] + [(r["label"], r["frame"]) for r in runs]
    grids = []
    for _, f in frames:
        e = (f["forecast_kwh"] - f["actual_kwh"]).abs() / 1000
        grids.append(e.groupby([f["timestamp"].dt.dayofweek, f["timestamp"].dt.hour]).mean().unstack().to_numpy())
    vmax = max(g.max() for g in grids)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, axes = plt.subplots(len(frames), 1, figsize=(9, 1.9 * len(frames)), sharex=True,
                             gridspec_kw={"hspace": 0.45})
    for ax, (name, _), g in zip(axes, frames, grids):
        im = ax.imshow(g, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
        ax.set_yticks(range(7), DAYS, fontsize=7); ax.grid(False)
        ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
        ax.set_title(f"{name}  (mean {np.nanmean(g):.1f} MWh)", loc="left", fontsize=8.5)
    axes[-1].set_xticks(range(0, 24, 2)); axes[-1].set_xlabel("hour of the day")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02); cb.set_label("MAE (MWh)"); cb.outline.set_visible(False)
    fig.suptitle("Where the errors are: MAE by weekday and hour (test period)", fontsize=10, fontweight="bold", x=0.45)
    fig.savefig(OUT / "fig9_error_heatmap.png"); plt.close(fig)


def window_mae(frame, col="forecast_kwh"):
    return np.abs(as_matrix(frame, col) - as_matrix(frame, "actual_kwh")).mean(1) / 1000


def fig_per_model(runs):
    """For each model's own report section: one forecast window and MAE per test window vs naive."""
    rows = []
    for r in runs:
        f = r["frame"]
        m, nv = window_mae(f), window_mae(f, "seasonal_naive_kwh")
        starts = f.groupby("window")["timestamp"].first()
        wins = int((m < nv).sum())
        rows.append({"model": r["label"], "seed": r["seed"], "MAE_kWh": f"{m.mean() * 1000:,.0f}",
                     "naive_MAE_kWh": f"{nv.mean() * 1000:,.0f}", "windows_better_than_naive": f"{wins} of {len(m)}",
                     "best_window": f"{starts.iloc[m.argmin()]:%d %b} ({m.min():.1f} MWh)",
                     "worst_window": f"{starts.iloc[m.argmax()]:%d %b} ({m.max():.1f} MWh)"})

        fig, ax = plt.subplots(figsize=(9, 3.4))
        x = np.arange(len(m))
        ax.bar(x - 0.2, nv, width=0.4, color=NAIVE[1], label=NAIVE[0], edgecolor="white", linewidth=1)
        ax.bar(x + 0.2, m, width=0.4, color=r["color"], label=r["label"], edgecolor="white", linewidth=1)
        ticks = x[::5]
        ax.set_xticks(ticks, [f"{starts.iloc[i]:%d %b}" for i in ticks], fontsize=8)
        ax.set_xlim(-0.7, len(m) - 0.3)
        ax.set_xlabel("start of the 96-hour test window (2014)"); ax.set_ylabel("MAE (MWh)")
        ax.set_title(f"{r['label']}: MAE of each test window vs seasonal naive "
                     f"(lower in {wins} of {len(m)} windows)", fontsize=9.5)
        ax.set_ylim(0, max(m.max(), nv.max()) * 1.18)
        ax.legend(fontsize=8, loc="upper center", ncol=2); ax.grid(axis="x", visible=False)
        fig.tight_layout(); fig.savefig(OUT / f"{r['key']}_window_mae.png"); plt.close(fig)

        w = int(np.argsort(m)[len(m) // 2])                       # a typical (median-error) window
        g = f[f["window"] == w]
        fig, ax = plt.subplots(figsize=(9, 3.4))
        ax.plot(g["timestamp"], g["actual_kwh"] / 1000, color=INK, lw=2.2, label="Actual")
        ax.plot(g["timestamp"], g["seasonal_naive_kwh"] / 1000, color=NAIVE[1], lw=1.4, ls="--",
                label=f"{NAIVE[0]} (MAE {nv[w]:.1f} MWh)")
        ax.plot(g["timestamp"], g["forecast_kwh"] / 1000, color=r["color"], lw=1.8,
                label=f"{r['label']} (MAE {m[w]:.1f} MWh)")
        ax.set_ylabel("Load (MWh)")
        ax.set_title(f"{r['label']}: a typical 96-hour test forecast, "
                     f"{g['timestamp'].iloc[0]:%a %d %b} – {g['timestamp'].iloc[-1]:%a %d %b %Y}", fontsize=9.5)
        ax.legend(fontsize=8, loc="upper left", ncol=3)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
        fig.tight_layout(); fig.savefig(OUT / f"{r['key']}_example_forecast.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "windows_vs_naive.csv", index=False)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    naive_m = json.loads((ROOT / "outputs" / runs[0]["key"] / "summary.json").read_text())["seasonal_naive_test"]
    table = metrics_table(runs)
    fig_accuracy(runs, naive_m)
    fig_horizon(runs)
    fig_examples(runs)
    fig_distribution(runs)
    fig_hour(runs)
    fig_parity(runs)
    fig_learning(runs)
    fig_cost(runs)
    fig_heatmap(runs)
    fig_per_model(runs)
    print(table.to_string(index=False))
    print(f"\nFigures and tables saved to {OUT}")


if __name__ == "__main__":
    main()
