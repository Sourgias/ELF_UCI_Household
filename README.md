# Energy Load Forecasting for a single household (UCI)

Short-term forecasting of the electricity load of one house, using the
[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
dataset (one-minute data, Dec 2006 – Nov 2010, with three sub-meters).

MSc in Data Science, International Hellenic University · Ioannis Sourgias

## Question

How well can we forecast the load of one house 15 minutes to one hour ahead (and one day ahead),
and does it help to forecast each part of the load (the sub-meters) separately and add them up?

Configurations follow Veit et al. (2014):

| Config | Meaning |
|---|---|
| 15x1 | next 15-minute bin |
| 60x1 | next hour, on hourly data |
| 15x4 | the 15-minute bin one hour ahead |

## Main results

RMSE in kW on the same final test (1 Feb – 31 Oct 2010), never used for any choice.

| Model | 15x1 | 60x1 | 15x4 |
|---|---|---|---|
| Persistence (last value) | 0.489 | 0.585 | 0.808 |
| Best simple rule (ols_blend) | 0.459 | 0.502 | 0.661 |
| Ridge | 0.368 | 0.431 | 0.649 |
| LSTM on 3D windows | 0.351 | 0.418 | 0.606 |
| LightGBM | 0.311 | 0.385 | 0.590 |
| **Bottom-up, reconciled with MinT (final model)** | **0.300** | **0.377** | **0.580** |

- The final model forecasts each sub-meter and the unmetered load separately and sums them.
  It is 28–39% better than persistence and 2–3.5% better than LightGBM; all differences have
  95% confidence intervals (day-block bootstrap) that exclude 0.
- Weather, hyperparameter tuning, training on recent data only and similar days add 0–1% or make things worse.
- The LSTM makes almost the same errors as the boosting models and stays behind them, also on 4 folds.
- Day-ahead (24 hours, forecast at midnight): LightGBM 0.575 kW; weather does not help there either.

## Evaluation protocol

- Development set: Jan 2007 – Jan 2010. Every choice of model, weight and setting is made on
  4 forward-chaining folds of it (TimeSeriesSplit).
- Final test: Feb – Oct 2010, the same for every config, predicted once at the end.
- Metrics: MAE, RMSE, R², CVRMSE, NRMSE, bias; day-block bootstrap for confidence intervals.
- All results are collected in `results/leaderboard.csv`.

## Repository

```
codes/      numbered scripts and the shared module elf_common.py
data/       prepared data (the raw file is zipped because of GitHub's size limit)
results/    one folder per script: report.txt, scores, plots; leaderboard.csv
notes/      CODE_INDEX.md (what each script does), notes.md (log of every run and its result)
reports/    summary PDF
```

Scripts, in order:

| Scripts | Topic |
|---|---|
| 01–02 | building the dataset, exploratory analysis |
| 03–06 | simple rules, Lazy Predict, Ridge and LightGBM, weather |
| 10 | tuning (Optuna: LightGBM, XGBoost, CatBoost, ExtraTrees) |
| 20–22 | LSTM on 3D windows, variants, full 4-fold evaluation |
| 30–32 | bottom-up, two-stage, blends, MinT reconciliation |
| 33–35 | one hour ahead: recursive, direct, MIMO |
| 36–39 | checks: training window, similar days, forward-filled targets, timing-tolerant error (APNE) |
| 40–41 | physics: rules after the forecast, physics-informed network |
| 50–51 | NILM: estimating the sub-meters from the main meter only |
| 60, 60b | prediction intervals: quantile LightGBM and conformal calibration |
| 70 | day-ahead |

Files in `codes/` without a number belong to an earlier version of the project and are kept for reference.
The full description of each script is in [`notes/CODE_INDEX.md`](notes/CODE_INDEX.md).

## Running

```powershell
git clone <repo url>
cd ELF_UCI_Household
pip install -r requirements.txt
cd codes
python 00_unzip_raw.py     # only needed to run 01
python paths.py            # every line should say (found)
python 05_baseline_models.py
```

Large prediction files (`predictions_*.csv`) are not in the repository; running a script recreates them.
Some scripts read another script's predictions (for example 32 reads 31), so run that one first.

## Reference

Veit, A., Goebel, C., Tidke, R., Doblander, C., & Jacobsen, H.-A. (2014).
Household electricity demand forecasting: benchmarking state-of-the-art methods. *Proc. ACM e-Energy*.
