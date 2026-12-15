# Transformer for electricity demand forecasting

CM4604 Research Trends, Group 6. Transformer part, by Tharusha Chamadith and Gagani Kulathilake.

This project forecasts the next **96 hours** of total electricity demand from the previous **512 hours**. It uses the ElectricityLoadDiagrams20112014 data (313 Portuguese clients, summed to one hourly series). It uses the same windows and splits as the team repository, so the results can be compared directly with the ANN, LSTM and TTM models.

## Who owns what

The code is in two halves so each of us can push our own part.

| Part | Owner | Files | What it does |
|---|---|---|---|
| **A · Data and evaluation** | Tharusha | `src/data.py`, `src/evaluate.py`, `scripts/prepare_data.py`, `scripts/compare.py`, `configs/` | Daylight-saving fix, calendar features, 512 → 96 windows, train-only scaling, seasonal-naive baseline, metrics in kWh, cost measurement, plots |
| **B · Model and training** | Gagani | `src/models/transformer.py`, `src/models/patchtst.py`, `src/models/__init__.py`, `src/train.py`, `scripts/run_experiment.py`, `scripts/sanity_check.py`, `scripts/tune.py` | Encoder–decoder Transformer, PatchTST variant, training loop with early stopping, multi-seed experiments, tuning grid |

LSTNet (2017 baseline for the model timeline) is split the same way:

| Part | Owner | Files | What it does |
|---|---|---|---|
| **LSTNet · Model and training** | Tharusha | `src/models/lstnet.py`, the `lstnet` section of `configs/*.json`, `--model lstnet` in `src/models/__init__.py`, `scripts/run_experiment.py`, `scripts/sanity_check.py`, `scripts/tune.py` | CNN + GRU + skip-GRU + autoregressive highway (Lai et al., 2018), 96-hour output, same training loop and windows |
| **LSTNet · Evaluation and results** | Gagani | `scripts/report_figures.py`, `outputs/report/`, `scripts/compare.py` (LSTNet row), `outputs/lstnet/`, `outputs/log_lstnet.txt`, `outputs/comparison.csv`, LSTNet results in this README | Test metrics over 3 seeds, cost, forecast plots, comparison with the Transformer and PatchTST |

Shared files: `README.md`, `requirements.txt`, `.gitignore`, `src/__init__.py`.

Inside the team repository the folder `data/raw/` is not needed: the code then reads the team's `electricity_processed_data/hourly_demand.csv` automatically.

Part B imports Part A (`WindowData`, `metrics`), so push Part A first, or push both in the same pull request.

## Setup

```powershell
python -m pip install -r requirements.txt
```

For a GPU, install the CUDA build of PyTorch from pytorch.org. The code also runs on a CPU, but training is much slower.

## How to run

```powershell
python scripts/prepare_data.py --team-data ../electricity_processed_data
```
This checks the data, repairs the daylight-saving hours and writes `outputs/data/data_report.json`. Add `--team-data <team repo>/electricity_processed_data` to confirm the windows match the team repository.

```powershell
python scripts/sanity_check.py --model transformer
```
This trains on 10 windows until the error is near zero, which proves the shapes, mask and scaling are wired correctly.

```powershell
python scripts/run_experiment.py --model transformer
```
This is the main experiment: 3 seeds, test metrics, time, memory and plots, written to `outputs/transformer/`.

```powershell
python scripts/run_experiment.py --model patchtst
```
This runs the optional PatchTST-style variant, written to `outputs/patchtst/`.

```powershell
python scripts/run_experiment.py --model lstnet
```
This runs LSTNet (2017, CNN + GRU), the earlier deep-learning model in the timeline, written to `outputs/lstnet/`.

```powershell
python scripts/report_figures.py
```
This makes the report figures and an extended metrics table from the saved predictions (no retraining), written to `outputs/report/`: accuracy bars, error by horizon, forecast examples, error spread across test windows, error by hour of day, forecast-vs-actual scatter, learning curves, accuracy against cost, a weekday × hour error heatmap, and for each model a typical forecast and its MAE per test window against seasonal naive. `metrics_extended.csv` adds sMAPE, bias, R², RSE and CORR (the LSTNet paper's measures) and MASE.

```powershell
python scripts/run_experiment.py --model transformer --config configs/ablation_calendar.json --out outputs/ablation_calendar
```
```powershell
python scripts/run_experiment.py --model transformer --config configs/ablation_dst_fix.json --out outputs/ablation_dst_fix
```
These are the two extra experiments: with calendar features, and with the daylight-saving fix.

```powershell
python scripts/compare.py
```
This collects every finished run into `outputs/comparison.csv`.

```powershell
python scripts/tune.py --max-epochs 20
```
This runs a small grid search on the **validation** split only, written to `outputs/tuning/`.

## Data and splits

| Split | Target period | Windows | Stride |
|---|---|---|---|
| Train | 2012-01-22 → 2013-12-31 | 16,937 | 1 hour |
| Validation | Jan–Jun 2014 | 45 | 96 hours |
| Test | Jul–Dec 2014 | 46 | 96 hours |

- **Input (default): 512 hours of scaled load only.** This is the same input the team's ANN, LSTM and TTM use (proposal section 5.6: "the same data-preparation procedure"). The decoder gets the last 48 known hours of load followed by 96 zeros.
- The standardisation mean and standard deviation are fitted on 2012–2013 only.
- **Default data = the team's data, unchanged** (`"dst_fix": false`), so every model is scored on the same targets.
- **Daylight-saving problem (recommended fix for the whole team).** The source stores the missing March hour as zeros and the repeated October hour as double load. Because of the 15-minute end-stamps, this distorts the 00:00 and 01:00 hours on six Sundays. `"dst_fix": true` replaces each one with the mean of the same hour a week before and a week after (`outputs/data/dst_fixes.csv`). One of the six days (2014-10-26) falls in the test period, so if the team adopts the fix, every model must use it.
- **Calendar features** (hour, weekday and month as sin/cos, weekend, Portuguese holiday) are available with `"use_calendar": true`. In our tests they made the model overfit (see Results), so they are an extra experiment, not the default.

## Model

The model follows published work rather than inventing a new design:

- **Encoder–decoder Transformer** (Vaswani et al., 2017): d_model 64, 4 heads, 2 encoder and 2 decoder layers, feed-forward size 128, dropout 0.1, sinusoidal positional encoding.
- **An input projection** before attention (the "N-space transformation" of L'Heureux, Grolinger and Capretz, 2022). Their calendar context module is available as an option (`use_calendar`).
- **Direct "generative" decoder** (Informer, Zhou et al., 2021, as implemented by Hertel et al., 2022). The decoder input is the last 48 known hours followed by 96 placeholders whose load is 0 (plus the real calendar when `use_calendar` is on). All 96 hours are forecast in one pass, with a causal mask.
- **Training** (Hertel et al., 2022; the team's notebook settings): AdamW with learning rate 5e-4 and weight decay 0.01, MAE (L1) loss, batch size 32, gradient clipping at 1.0. The learning rate is halved after 4 epochs without improvement. Early stopping uses patience 8 with a maximum of 50 epochs and restores the best weights. Mixed precision is used on the GPU.
- **Optional variant: PatchTST** (Nie et al., 2023). It uses patches of 16 hours with stride 8 (64 tokens), instance normalisation, an encoder only, and a linear head.
- **Earlier baseline: LSTNet** (Lai et al., 2018; code: laiguokun/LSTNet). It uses the authors' settings for the electricity data: 100 convolution filters of width 6, a GRU with 100 units, a skip-GRU with 5 units and skip 24 (the daily period), an autoregressive highway over the last 24 hours, and dropout 0.2. The only change is the output: the original predicts one value h hours ahead; here the linear layer and the highway output all 96 hours, so it is tested on the same windows. It uses the same 512-hour input and the same training loop as the other models, so only the architecture differs. Its own dataset (`electricity.txt`, 321 clients) comes from the same UCI source as the team's data, but with different clients and scaling, so the team's `hourly_demand.csv` is used.

## Proposal checklist

How this code covers what the group proposal asks of the Transformer (sections 2.2, 5.3 and 5.6):

| Proposal requirement | Where it is done |
|---|---|
| O7: implement and evaluate a lightweight Transformer on the common dataset | `src/models/transformer.py` (≈ 0.17 M parameters), `scripts/run_experiment.py` |
| 5.3: self-attention, no recurrence, parallel processing | Encoder–decoder `nn.Transformer`; all 512 hours are processed at once |
| 5.6: same dataset, same series, same preparation | Uses the team's `hourly_demand.csv` (313 clients), load-only input by default; `prepare_data.py --team-data` proves the windows and targets match the team repository |
| 5.6: same chronological train / validation / test periods | 2012–2013 / Jan–Jun 2014 / Jul–Dec 2014, identical window positions |
| 5.6: same forecast horizon | 96 hours |
| 5.6: same input context as TTM | 512 hours (TTM's 512 context) |
| 5.6: MAE, RMSE and MAPE | `src/evaluate.py`, computed in kWh on all 46 × 96 test hours |
| O8 / 5.6: training time | `train_seconds` (wall clock, GPU synchronised) |
| O8 / 5.6: inference time | `inference_seconds` and `inference_ms_per_window` (after a warm-up pass) |
| O8 / 5.6: peak memory usage | `peak_train_memory_MB`, `peak_inference_memory_MB` (GPU) and `peak_process_RAM_MB` (CPU) |
| O8 / 5.6: model size or parameter count | `params` and `model_file_MB` |
| 5.6: seasonal naive as a reference, not one of the four models | Reported next to every result (lag 168 hours) |
| 4.4 (lessons from the literature): repeat runs, careful tuning | 3 seeds, mean ± standard deviation; `scripts/tune.py` grid on validation only |
| 5.3: does attention justify the extra cost? | `outputs/comparison.csv` puts accuracy and cost side by side; the team adds the ANN, LSTM and TTM rows |

## Outputs

`outputs/<model>/`:
- `summary.csv` / `summary.json`: mean ± standard deviation over seeds, with seasonal naive alongside.
- `results_per_seed.csv`: MAE, RMSE, MAPE, MAE by 24-hour block, parameters, training time, inference time, peak GPU memory and model file size.
- `mae_by_horizon.png`: error by hours ahead.
- `seed_<n>/`: `model.pt`, `history.csv`, `loss_curve.png`, `test_forecasts.png`, and `test_predictions.csv` (one row per test hour, for the team's combined comparison).

## Results

Test period July–December 2014: 46 windows × 96 hours. Measured on an NVIDIA RTX 3050 Laptop GPU (6 GB), with mean ± standard deviation over seeds 42, 43 and 44 (`outputs/comparison.csv`).

| Model | Seeds | MAE (kWh) | RMSE (kWh) | MAPE (%) | MAE vs naive (%) | Parameters | Train (s) | Inference (ms/window) | Peak GPU train (MB) | Peak RAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| Seasonal naive | - | 12,605.79 | 19,615.53 | 5.49 | - | - | - | - | - | - |
| LSTNet (load only) | 3 | 9,390.52 ± 203.72 | 14,642.76 ± 248.27 | 4.46 ± 0.09 | 25.51 ± 1.62 | 86,521.00 | 139.94 ± 63.66 | 0.15 ± 0.00 | 126.88 | 1,232.92 ± 29.78 |
| Transformer (load only) | 3 | 10,721.22 ± 332.45 | 16,234.10 ± 686.54 | 5.15 ± 0.14 | 14.95 ± 2.64 | 168,001.00 | 247.82 ± 62.98 | 0.27 ± 0.08 | 151.91 ± 1.15 | 1,102.36 |
| PatchTST (load only) | 3 | 10,691.18 ± 285.75 | 16,197.34 ± 287.13 | 5.20 ± 0.26 | 15.19 ± 2.27 | 1,194,336.00 | 106.39 ± 12.90 | 0.08 ± 0.01 | 71.48 | 1,071.39 ± 28.21 |
| Transformer + calendar features | 1 | 13,674.39 | 20,473.38 | 6.12 | -8.48 | 169,025.00 | 158.67 | 0.21 | 155.03 | 1,124.16 |
| Seasonal naive, DST-fixed data | - | 12,554.00 | 19,517.81 | 5.45 | - | - | - | - | - | - |
| Transformer, DST-fixed data | 1 | 10,673.29 | 16,335.86 | 5.10 | 14.98 | 168,001.00 | 219.25 | 0.24 | 153.24 | 1,103.78 |

What the numbers show:
- **The Transformer beats seasonal naive by about 15% in MAE** (10,721 vs 12,606 kWh), consistently across all three seeds. RMSE and MAPE are lower too.
- **The first day is the most accurate.** Transformer MAE for hours 1–24 / 25–48 / 49–72 / 73–96 is 9,608 / 11,840 / 10,153 / 11,283 kWh; later days vary with the test weeks rather than growing steadily.
- **The PatchTST variant is as accurate** (10,691 kWh; the difference is well inside one standard deviation). It trains 2.3× faster and predicts about 3× faster, because attention runs over 64 patches instead of 512 hours. But it has 7× more parameters, mostly in its flatten head.
- **LSTNet (2017) is the most accurate model here**: 9,391 kWh MAE, 25.5% better than naive and about 12% better than both Transformers, with the smallest spread across seeds and half the Transformer's parameters. Its MAE for hours 1–24 / 25–48 / 49–72 / 73–96 is 6,962 / 10,211 / 9,434 / 10,956 kWh, so most of its lead is on the first day. Likely reasons: its autoregressive highway (a linear model on the last 24 hours) and the skip-GRU, which links the same hour on consecutive days, match this smooth, strongly daily series, and with two years of training data the simpler model generalises better. This fits the finding that simple linear components often beat Transformers on long-term forecasting (Zeng et al., 2023). A newer architecture does not guarantee better accuracy on a small single-series dataset.
- **Calendar features hurt.** With them the model overfits from epoch 2 and does worse than seasonal naive. With only two years of training data, the extra inputs let it memorise rather than generalise. This is why the default input is load only.
- **The daylight-saving fix changes little** (10,673 vs 10,721 kWh on one seed), but it is still the correct data. If the team adopts it, every model must use it.
- Training stops early (best epoch 5–12) because the validation error stops improving. Training is cheap: about 4 minutes on the GPU.

For context: the team repository's earlier Keras Transformer reported 10,199 kWh MAE on **168 → 96** windows (45 test windows, naive 12,761). That is a different setting, so it is not directly comparable.

Ready for the team comparison: add the other models' rows to `outputs/comparison.csv` with the same columns, measured on the same machine.

## References

- Vaswani, A. et al. (2017) Attention is all you need. *NeurIPS*.
- L'Heureux, A., Grolinger, K. and Capretz, M.A.M. (2022) Transformer-based model for electrical load forecasting. *Energies*, 15(14), 4993.
- Hertel, M. et al. (2022) Evaluation of Transformer architectures for electrical load time-series forecasting. doi:10.58895/ksp/1000151141-6. Code: KIT-IAI/Transformer-Networks-for-Electrical-Load-Time-Series-Forecasting.
- Hertel, M. et al. (2023) Transformer training strategies for forecasting multiple load time series. arXiv:2306.10891.
- Zhou, H. et al. (2021) Informer: beyond efficient Transformer for long sequence time-series forecasting. *AAAI*.
- Lai, G., Chang, W.-C., Yang, Y. and Liu, H. (2018) Modeling long- and short-term temporal patterns with deep neural networks. *SIGIR*. arXiv:1703.07015.
- Zeng, A. et al. (2023) Are Transformers effective for time series forecasting? *AAAI*.
- Nie, Y. et al. (2023) A time series is worth 64 words: long-term forecasting with Transformers. *ICLR*.
- Trindade, A. (2015) ElectricityLoadDiagrams20112014. UCI Machine Learning Repository.
