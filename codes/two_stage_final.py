# -*- coding: utf-8 -*-
"""
two_stage_final.py  --  TWO-STAGE model under the SAME protocol as bottom_up_final_v2.py  (dev / final test, frozen design, purge)

What "two-stage" means here (the pipeline of the earlier notebook, rebuilt on the v2 features and protocol):
  Stage 1 : one XGBoost per sub-meter (sub1, sub2, sub3). Out-of-fold (OOF) predictions are made on the development set with
            forward-chaining folds (TimeSeriesSplit, same folds/gap as v2); for the test set the models are refitted on the full
            development set.  The tuned parameters are the ones bottom_up_final_v2.py already found (they only saw the dev set).
  Stage 2 : ONE XGBoost for the TOTAL active power whose inputs are the v2 base features + the 3 Stage-1 predictions
            (OOF predictions in training, real predictions on the test set).  Tuned with Optuna (same search space, 25 trials, same folds).
  Physics floor (as in the notebook): total_pred = max(total_pred, sum of the 3 predicted sub-meters in kW).
  Reported: "Two-stage XGB + floor" (the PRE-SPECIFIED two-stage model) and "Two-stage XGB" (without floor).
  NOT included (did not help in the notebook, would need their own tuning budget): LSTM / ANN / meta-model stacking.

Difference to bottom-up: bottom-up SUMS the component forecasts (unmetered has its own model); two-stage feeds the component
forecasts into a model for the total.

PROTOCOL
  MODE=dev   : stage-1 OOF, stage-2 tuning and stage-2 OOF on the development set only. The test set is never predicted or scored.
               Compared on exactly the same development rows with the BU / Direct / linear predictions saved by bottom_up_final_v2.py.
  MODE=final : refits on the full development set, scores the test set ONCE. The design is frozen by the dev run
               (twostage_dev_done_<TAG>.json); a flag file blocks re-runs (ALLOW_RERUN=1 only for technical re-runs).
  Pre-specified comparison: "Two-stage XGB + floor" vs "BU final" (secondary; the primary test of the project remains BU final vs Direct).
Requirements (same folder): bottom_up_final_v2.py outputs for the SAME configuration, i.e. final_params_<TAG>.json,
  final_predictions_<TAG>_dev.csv and final_predictions_<TAG>_final.csv (and final_seed_variation_<TAG>_final.csv for the seed table).
Run: MODE=dev python two_stage_final.py  ->  MODE=final python two_stage_final.py   (FREQ_MIN / HORIZON as environment variables) -- or just run run_two_stage.py
"""

# --- paths (added 2026-12-01): project folders come from codes\paths.py (see README.md). Originals: archive\original_paths_2026-12-01\
import os as _os, sys as _sys
try:
    _CODE_DIR = _os.path.dirname(_os.path.abspath(__file__))
except NameError:                     # pasted into a console: run from the codes folder
    _CODE_DIR = _os.getcwd()
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)
import paths as P

# (2026-12-01) every file this script reads/writes by plain name (params .json, predictions, plots, flags) lives in results\runs
_os.makedirs(P.RUNS_DIR, exist_ok=True)
_os.chdir(P.RUNS_DIR)
print(f"Working folder (outputs): {P.RUNS_DIR}")
# -------------------------------------------------------------------------------------------------------------------------
import gc, time, json, os, warnings
import numpy as np
import pandas as pd
import holidays
import xgboost as xgb
import optuna
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
pd.set_option("display.max_columns", None); pd.set_option("display.max_rows", None)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
pd.set_option("display.float_format", lambda x: f"{x:.6f}")
T0 = time.time()

# ================================================================
# 0. SETTINGS (identical to bottom_up_final_v2.py)
# ================================================================
RANDOM_STATE = 42
QUICK = os.environ.get("QUICK") == "1"     # smoke test only (2 trials); needs the _quick outputs of bottom_up_final_v2.py
FREQ_MIN = int(os.environ.get("FREQ_MIN", 15))
HORIZON = int(os.environ.get("HORIZON", 4))
FOLDS = 4
N_TRIALS = 25
SEEDS = [42, 1, 2, 3, 4]
N_BOOT = 500
MODE = os.environ.get("MODE", "dev").lower()
assert MODE in ("dev", "final"), "MODE must be 'dev' or 'final'"
if QUICK:
    N_TRIALS, N_BOOT, SEEDS = 2, 50, [42, 1]
assert 1440 % FREQ_MIN == 0 and FREQ_MIN % 15 == 0, "FREQ_MIN must divide 1440 and be a multiple of 15"
HOURS = FREQ_MIN / 60.0
SPD = 1440 // FREQ_MIN
GAP = HORIZON - 1
BLOCK = SPD
TAG = f"{FREQ_MIN}min_h{HORIZON}" + ("_quick" if QUICK else "")
# WEATHER=1 adds 5 observed weather variables (known at prediction time, NOT a forecast of the target hour) to EVERY model of the two-stage chain
# (the three sub-meter models and the total model) and fits a Direct XGB with the same features; all outputs get the suffix _wx, the no-weather files are untouched.
WEATHER = os.environ.get("WEATHER", "0") == "1"
WEATHER_MODE = os.environ.get("WEATHER_MODE", "causal")        # causal: hourly value held until the next one | interp: linear in time (looks up to 45 min ahead)
WEATHER_PATH = os.environ.get("WEATHER_DATA", str(P.WEATHER_FILE))
W_COLS = ["temperature_2m", "apparent_temperature", "wind_speed_10m", "relative_humidity_2m", "rain"]
WTAG = TAG + ("_wx" if WEATHER else "")
assert SPD - HORIZON > 0, "HORIZON must be shorter than one day"

DATA_PATH = os.environ.get("POWER_DATA", str(P.POWER_FILE))
DEVICE = os.environ.get("XGB_DEVICE", "cuda")
BASE_XGB = dict(tree_method="hist", device=DEVICE)
OUT = f"{WTAG}_{MODE}"

V2_PARAMS = f"final_params_{TAG}.json"                    # read only
V2_PRED = f"final_predictions_{TAG}_{MODE}.csv"           # read only (BU / Direct / linear / naive predictions of the same mode)
V2_SEEDS = f"final_seed_variation_{TAG}_final.csv"        # read only
TS_PARAMS = f"twostage_params_{WTAG}.json"                 # stage-2 parameters (own file)
TS_S1_OOF = f"twostage_s1_oof_{WTAG}.npy"                  # stage-1 OOF predictions of the main seed (made in dev, reused in final)
DEV_DONE = f"twostage_dev_done_{WTAG}.json"
DONE_FLAG = f"final_test_done_twostage_{WTAG}.flag"
for need in (V2_PARAMS, V2_PRED):
    if not os.path.exists(need):
        raise SystemExit(f"Missing {need}. Run bottom_up_final_v2.py (run_all.py) for {TAG} first, in the SAME folder.")
if MODE == "final":
    if not os.path.exists(DEV_DONE):
        raise SystemExit(f"{DEV_DONE} not found: run MODE=dev first (the design must be frozen before the test set is scored).")
    if os.path.exists(DONE_FLAG) and os.environ.get("ALLOW_RERUN") != "1":
        raise SystemExit(f"The final test of the two-stage model for '{TAG}' was already evaluated ({DONE_FLAG}). Set ALLOW_RERUN=1 only for a technical re-run.")
print("Script version: two_stage v1.0 (same data pipeline, folds, purge and tuning budget as bottom_up_final_v2.py v2.2)")
print(f"MODE = {MODE.upper()}  ({'test set is NOT used' if MODE == 'dev' else 'test set evaluated once, design frozen in dev'})")
v2_cache = json.load(open(V2_PARAMS))
for g in ("sub1", "sub2", "sub3"):
    assert g in v2_cache, f"stage-1 parameters '{g}' not found in {V2_PARAMS}"
if WEATHER:
    assert "direct" in v2_cache, f"'direct' parameters not found in {V2_PARAMS}"
    print(f"WEATHER = ON (mode {WEATHER_MODE}); outputs carry the suffix _wx")
ts_cache = json.load(open(TS_PARAMS)) if os.path.exists(TS_PARAMS) else {}

# ================================================================
# 1. DATA  (same cleaning as before; date parsing written so it also works on pandas 3)
# ================================================================
print(f"Loading power data... (resolution {FREQ_MIN} min, horizon {HORIZON} step = {HORIZON * FREQ_MIN} min)")
df = pd.read_csv(DATA_PATH, sep=";", na_values=["?", "NaN", ""], low_memory=False)
df.index = pd.to_datetime(df.pop("Date") + " " + df.pop("Time"), format="%d/%m/%Y %H:%M:%S")
df.index.name = "Datetime"
df = df.apply(pd.to_numeric, errors="coerce")
df = df[~df.index.strftime("%Y-%m").isin(["2006-12", "2008-08", "2010-11"])].copy()
if "Global_intensity" in df.columns:
    df = df.drop(columns=["Global_intensity"])
df = df.ffill().bfill()

unmet_raw = (df["Global_active_power"] * (1000.0 / 60.0)) - df["Sub_metering_1"] - df["Sub_metering_2"] - df["Sub_metering_3"]
neg_share = (unmet_raw < 0).mean()
print(f"[Diagnostic] minutes where subs > total: {neg_share*100:.2f}%  (expected ~0.01%)")
assert neg_share < 0.05, "Unmetered formula/data problem!"
df["Unmetered_Load"] = unmet_raw.clip(lower=0)

# ================================================================
# 2. FEATURES  (lags/windows are defined in HOURS so they cover the same time spans at any resolution)
# ================================================================
def h2s(h):
    return int(round(h * 60 / FREQ_MIN))

LAG_HOURS = [0.25, 0.5, 1, 2, 4, 24, 48]          # = [1, 2, 4, 8, 16, 96, 192] steps at 15 min
ROLL_HOURS = [1, 2, 4, 24]                        # = [4, 8, 16, 96] steps at 15 min
LAGS = sorted({h2s(h) for h in LAG_HOURS if h * 60 >= FREQ_MIN})       # lags shorter than one step do not exist
ROLLS = sorted({max(h2s(h), 2) for h in ROLL_HOURS})                   # floor 2: rolling std of 1 sample = NaN -> dropna() wipes the data
print(f"Lags (steps): {LAGS} | rolling windows (steps): {ROLLS}")

def add_advanced_features(data, lags, rolling_windows, cols):
    nf = {}
    for col in cols:
        for lag in lags:
            nf[f"{col}_lag_{lag}"] = data[col].shift(lag)
        for win in rolling_windows:
            nf[f"{col}_roll_mean_{win}"] = data[col].shift(1).rolling(window=win, min_periods=win).mean()
            nf[f"{col}_roll_std_{win}"] = data[col].shift(1).rolling(window=win, min_periods=win).std()
    return pd.DataFrame(nf, index=data.index)

def build_forecasting_dataset(df_raw):
    print(f"Building {FREQ_MIN}-minute dataset...")
    aggregations = {c: ["mean", "last", "min", "max", "std"] for c in
                    ["Global_active_power", "Global_reactive_power", "Unmetered_Load",
                     "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Voltage"]}
    rule = f"{FREQ_MIN}min"
    df_res = df_raw.resample(rule).agg(aggregations)
    df_res.columns = [f"{c[0]}_{c[1]}" for c in df_res.columns]
    df_res = df_res.dropna()

    hour, minute, dow, doy = df_res.index.hour, df_res.index.minute, df_res.index.dayofweek, df_res.index.dayofyear
    mod = hour * 60 + minute
    df_res["Time_sin"], df_res["Time_cos"] = np.sin(2*np.pi*mod/1440.0), np.cos(2*np.pi*mod/1440.0)
    df_res["DayOfWeek_sin"], df_res["DayOfWeek_cos"] = np.sin(2*np.pi*dow/7.0), np.cos(2*np.pi*dow/7.0)
    df_res["DayOfYear_sin"], df_res["DayOfYear_cos"] = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)
    fr_h = holidays.France()
    df_res["Is_Holiday"] = df_res.index.map(lambda d: int(d.date() in fr_h))
    df_res["Is_Weekend"] = (df_res.index.dayofweek >= 5).astype(int)

    df_res["Active_energy_kWh"] = df_res["Global_active_power_mean"] * HOURS
    df_res["Sub1_energy_kWh"] = df_raw["Sub_metering_1"].resample(rule).sum() / 1000.0
    df_res["Sub2_energy_kWh"] = df_raw["Sub_metering_2"].resample(rule).sum() / 1000.0
    df_res["Sub3_energy_kWh"] = df_raw["Sub_metering_3"].resample(rule).sum() / 1000.0
    df_res["SubSum_energy_kWh"] = df_res["Sub1_energy_kWh"] + df_res["Sub2_energy_kWh"] + df_res["Sub3_energy_kWh"]
    df_res["Reactive_energy_kVArh"] = df_res["Global_reactive_power_mean"] * HOURS

    cols_to_lag = ["Global_active_power_last", "Global_active_power_mean", "Global_reactive_power_last", "Global_reactive_power_mean",
                   "Unmetered_Load_last", "Unmetered_Load_mean", "Sub_metering_1_last", "Sub_metering_1_mean",
                   "Sub_metering_2_last", "Sub_metering_2_mean", "Sub_metering_3_last", "Sub_metering_3_mean",
                   "Voltage_last", "Voltage_mean"]
    hist = add_advanced_features(df_res, LAGS, ROLLS, cols_to_lag)
    df_res = pd.concat([df_res, hist], axis=1)

    # ---- EXTRA features (kept apart: NaNs allowed, so they do not change the row set) ----
    # target = value at t+HORIZON, so "same slot yesterday" = lag (SPD - HORIZON), 2 days ago = (2*SPD - HORIZON), last week = (7*SPD - HORIZON)
    ex = {}
    for nm, col in [("um", "Unmetered_Load_mean"), ("ga", "Global_active_power_mean"),
                    ("s1", "Sub_metering_1_mean"), ("s2", "Sub_metering_2_mean"), ("s3", "Sub_metering_3_mean")]:
        for k in (1, 2, 7):
            ex[f"ex_{nm}_lag_{k}d"] = df_res[col].shift(k * SPD - HORIZON)
    um = df_res["Unmetered_Load_mean"]
    ex["ex_um_roll_mean_2d"] = um.shift(1).rolling(2 * SPD, min_periods=2 * SPD).mean()
    ex["ex_um_roll_mean_7d"] = um.shift(1).rolling(7 * SPD, min_periods=7 * SPD).mean()
    ex["ex_um_roll_q10_1d"] = um.shift(1).rolling(SPD, min_periods=SPD).quantile(0.1)
    ex["ex_um_roll_max_1d"] = um.shift(1).rolling(SPD, min_periods=SPD).max()
    extras = pd.DataFrame(ex, index=df_res.index)

    # ---- naive references (not features) ----
    ga = df_res["Global_active_power_mean"]
    naive = pd.DataFrame({"Naive: persistence": ga, "Naive: same slot yesterday": ga.shift(SPD - HORIZON)}, index=df_res.index)

    df_res["target_active"] = df_res["Global_active_power_mean"].shift(-HORIZON)
    df_res["target_sub1"] = df_res["Sub1_energy_kWh"].shift(-HORIZON)
    df_res["target_sub2"] = df_res["Sub2_energy_kWh"].shift(-HORIZON)
    df_res["target_sub3"] = df_res["Sub3_energy_kWh"].shift(-HORIZON)
    final = df_res.dropna()
    assert len(final) > 1000, "dropna() removed (almost) all rows: check lags/rolling windows"
    return final, extras.loc[final.index], naive.loc[final.index]

df_15, extras, naive = build_forecasting_dataset(df)

if WEATHER:
    dfw = pd.read_csv(WEATHER_PATH, parse_dates=["date"]).set_index("date").sort_index()
    dfw.index = (dfw.index.tz_convert("Europe/Paris") if dfw.index.tz is not None else dfw.index.tz_localize("UTC").tz_convert("Europe/Paris")).tz_localize(None)
    dfw = dfw[~dfw.index.duplicated(keep="first")][W_COLS]
    rule_w = f"{FREQ_MIN}min"
    if WEATHER_MODE == "interp":
        w = dfw.resample(rule_w).asfreq()
        cont = ["temperature_2m", "apparent_temperature", "wind_speed_10m", "relative_humidity_2m"]
        w[cont] = w[cont].interpolate(method="time"); w["rain"] = w["rain"].ffill().fillna(0)
    else:
        w = dfw.resample(rule_w).ffill() if FREQ_MIN < 60 else dfw.resample(rule_w).asfreq().ffill()
    wx = w.reindex(df_15.index)
    n_na = int(wx.isna().any(axis=1).sum())
    wx = wx.ffill().bfill()
    assert not wx.isna().any().any(), "weather data does not cover the dataset"
    wx.columns = ["wx_" + c for c in wx.columns]
    df_15 = pd.concat([df_15, wx], axis=1)
    print(f"[Weather] {len(W_COLS)} variables added ({WEATHER_MODE}); rows without weather before filling: {n_na}")
subs_next_kw = (df_15["target_sub1"] + df_15["target_sub2"] + df_15["target_sub3"]) / HOURS
resid = df_15["target_active"] - subs_next_kw
print(f"[Diagnostic] targets where subs > total (before clip): {(resid < 0).mean()*100:.2f}%")
df_15["target_unmet"] = resid.clip(lower=0)

# ================================================================
# 3. SPLIT & SCALING (80/20 chronological, as before)
# ================================================================
split_idx = int(len(df_15) * 0.80)
# purge: with HORIZON > 1 the labels of the last training rows reach into the test period -> drop the last GAP training rows (GAP = 0 for HORIZON = 1, nothing changes)
n_tr = split_idx - GAP
train, test = df_15.iloc[:n_tr].copy(), df_15.iloc[split_idx:].copy()
print(f"[Purge] {GAP} training rows dropped before the test boundary -> train rows {len(train)} (expected {split_idx - GAP})")
target_cols = ["target_active", "target_sub1", "target_sub2", "target_sub3", "target_unmet"]
feature_cols = [c for c in df_15.columns if c not in target_cols]
scaler = MinMaxScaler((0, 1))
X_tr = scaler.fit_transform(train[feature_cols]); X_te = scaler.transform(test[feature_cols])
X_tr_ex = np.hstack([X_tr, extras.iloc[:n_tr].values])
X_te_ex = np.hstack([X_te, extras.iloc[split_idx:].values])
print(f"Base features: {X_tr.shape[1]} | with extras: {X_tr_ex.shape[1]} | train rows {len(X_tr)} | test rows {len(X_te)}")

Y = {"sub1": train["target_sub1"].values, "sub2": train["target_sub2"].values, "sub3": train["target_sub3"].values,
     "unmet": train["target_unmet"].values, "direct": train["target_active"].values}
YT = {"sub1": test["target_sub1"].values, "sub2": test["target_sub2"].values, "sub3": test["target_sub3"].values,
      "unmet": test["target_unmet"].values, "direct": test["target_active"].values}
y_test_active = YT["direct"]
naive_te = naive.iloc[split_idx:]

# ================================================================
# 4. MODEL FACTORY + TUNING (same search space as v2)
# ================================================================
def mk(p, seed):
    return {**p, **BASE_XGB, "objective": "reg:squarederror", "random_state": seed}

def fp_reg(p):
    def fp(Xa, ya, Xb, seed=RANDOM_STATE):
        m = xgb.XGBRegressor(**mk(p, seed))
        m.fit(Xa, ya, verbose=False)
        return np.maximum(m.predict(Xb), 0)
    return fp

def suggest(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 450, step=50),
        "max_depth": trial.suggest_int("max_depth", 4, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
        "min_child_weight": trial.suggest_int("min_child_weight", 3, 20),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}

def tune_stage2(X, y):
    if "stage2" in ts_cache:
        print("  [stage2] params from cache"); return ts_cache["stage2"]
    assert MODE == "dev", "stage-2 parameters must be tuned in MODE=dev (they are read from the cache in final mode)"
    cv = TimeSeriesSplit(n_splits=FOLDS, gap=GAP)
    def obj(trial):
        fp = fp_reg(suggest(trial))
        return np.mean([mean_squared_error(y[va], fp(X[tr], y[tr], X[va])) for tr, va in cv.split(X)])
    s = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    s.optimize(obj, n_trials=N_TRIALS)
    print(f"  [stage2] best CV RMSE = {np.sqrt(s.best_value):.6f}")
    ts_cache["stage2"] = s.best_params; json.dump(ts_cache, open(TS_PARAMS, "w"), indent=1)
    return ts_cache["stage2"]

# ================================================================
# 5. STAGE 1: OOF predictions of sub1/sub2/sub3 on the development set (+ test predictions in final mode)
# ================================================================
S1 = ("sub1", "sub2", "sub3")
tscv = TimeSeriesSplit(n_splits=FOLDS, gap=GAP)
fp1 = {g: fp_reg(v2_cache[g]) for g in S1}

def stage1(seed):
    oof = np.full((len(X_tr), 3), np.nan); te = np.zeros((len(X_te), 3)) if MODE == "final" else None
    for j, g in enumerate(S1):
        for tr, va in tscv.split(X_tr):
            oof[va, j] = fp1[g](X_tr[tr], Y[g][tr], X_tr[va], seed)
        if MODE == "final":
            te[:, j] = fp1[g](X_tr, Y[g], X_te, seed)
        gc.collect()
    return oof, te

print("\n--- Stage 1: sub-meter models (tuned parameters taken from bottom_up_final_v2.py, dev-only) ---")
if os.path.exists(TS_S1_OOF) and np.load(TS_S1_OOF).shape == (len(X_tr), 3):
    oof_main = np.load(TS_S1_OOF)
    te_main = None
    if MODE == "final":
        te_main = np.column_stack([fp1[g](X_tr, Y[g], X_te, RANDOM_STATE) for g in S1])
    print("  stage-1 OOF loaded from", TS_S1_OOF)
else:
    oof_main, te_main = stage1(RANDOM_STATE)
    np.save(TS_S1_OOF, oof_main)
print(f"  done ({(time.time()-T0)/60:.1f} min elapsed)")
r = np.isfinite(oof_main).all(axis=1)             # rows with a stage-1 OOF prediction (the first fold has none)
print(f"[Stage-2 rows] {r.sum()} of {len(r)} development rows have stage-1 OOF predictions (the first, earliest fold does not).\n"
      f"               Stage 2 is trained on these rows only; BU/Direct use all development rows. This slightly disadvantages the two-stage model.")
Xr = np.hstack([X_tr[r], oof_main[r]]); yr = Y["direct"][r]

# ================================================================
# 6. STAGE 2: tune, OOF (dev) / test prediction (final)
# ================================================================
print("\n--- Stage 2: total active power from base features + 3 stage-1 predictions ---")
p2 = tune_stage2(Xr, yr)
fp2 = fp_reg(p2)

def floor_kw(pred, s1_pred):
    return np.maximum(pred, s1_pred.sum(axis=1) / HOURS)

if MODE == "dev":
    cv2 = TimeSeriesSplit(n_splits=FOLDS, gap=GAP)
    oof2 = np.full(len(Xr), np.nan)
    for tr, va in cv2.split(Xr):
        oof2[va] = fp2(Xr[tr], yr[tr], Xr[va])
    rows_r = np.where(r)[0]
    ok = np.isfinite(oof2)
    ev_rows = rows_r[ok]
    ev_index = train.index[ev_rows]
    y_eval = Y["direct"][ev_rows]
    raw = oof2[ok]
    s1_ev = oof_main[ev_rows]
else:
    Xte2 = np.hstack([X_te, te_main])
    raw = fp2(Xr, yr, Xte2)
    ev_index = test.index
    y_eval = YT["direct"]
    s1_ev = te_main
fl = floor_kw(raw, s1_ev)
print(f"  done ({(time.time()-T0)/60:.1f} min elapsed) | physics-floor corrections: {int((fl > raw + 1e-12).sum())} of {len(raw)} rows")

# ================================================================
# 6b. (WEATHER=1 only) Direct XGB with the same features, parameters fixed to the ones v2 found WITHOUT weather (no new tuning)
# ================================================================
if WEATHER:
    fpd = fp_reg(v2_cache["direct"])
    if MODE == "dev":
        oof_d = np.full(len(X_tr), np.nan)
        for tr, va in tscv.split(X_tr):
            oof_d[va] = fpd(X_tr[tr], Y["direct"][tr], X_tr[va])
        raw_d = oof_d[ev_rows]
        assert np.isfinite(raw_d).all()
    else:
        raw_d = fpd(X_tr, Y["direct"], X_te)

# ================================================================
# 7. ALIGN WITH THE v2 PREDICTIONS (same rows) AND COMPARE
# ================================================================
v2 = pd.read_csv(V2_PRED, index_col=0, parse_dates=True)
common = v2.index.intersection(pd.DatetimeIndex(ev_index))
assert len(common) > 1000, f"only {len(common)} rows in common with {V2_PRED}: do the settings (FREQ_MIN, HORIZON) match?"
pos = pd.Series(np.arange(len(ev_index)), index=pd.DatetimeIndex(ev_index)).loc[common].values
assert np.allclose(v2.loc[common, "actual"].values, y_eval[pos], atol=1e-6), "targets differ from the v2 run: data pipeline mismatch"
y_c = y_eval[pos]
TOT = {"Two-stage XGB + floor": fl[pos], "Two-stage XGB": raw[pos]}
if WEATHER:
    TOT["Direct XGB + weather"] = raw_d[pos]
for k in ["BU final", "BU baseline", "Direct XGB", "Direct XGB + extras", "Ridge", "Linear regression",
          "Naive: persistence", "Naive: same slot yesterday"]:
    if k in v2.columns:
        TOT[k] = v2.loc[common, k].values
print(f"\nEvaluation set: {'TEST' if MODE == 'final' else 'development OOF'} | rows = {len(y_c)} (same rows for every model)")

def get_metrics(y, p):
    return mean_absolute_error(y, p), np.sqrt(mean_squared_error(y, p)), r2_score(y, p)

ref_rmse = get_metrics(y_c, TOT["BU final"])[1]
rows = []
for k, p in TOT.items():
    mae, rmse, r2 = get_metrics(y_c, p)
    rows.append({"Model": k, "MAE": mae, "RMSE": rmse, "R2": r2, "RMSE vs BU final %": (rmse / ref_rmse - 1) * 100,
                 "RMSE vs Direct %": (rmse / get_metrics(y_c, TOT["Direct XGB"])[1] - 1) * 100})
res = pd.DataFrame(rows).set_index("Model").sort_values("RMSE")
print("\n" + "=" * 110 + f"\nTWO-STAGE vs BOTTOM-UP vs DIRECT ({'TEST' if MODE == 'final' else 'development OOF'}, kW, {FREQ_MIN}-min resolution, horizon {HORIZON} step = {HORIZON*FREQ_MIN} min)\n" + "=" * 110)
print(res.to_string()); res.to_csv(f"two_stage_results_{OUT}.csv")
pd.DataFrame(TOT, index=common).assign(actual=y_c).to_csv(f"two_stage_predictions_{OUT}.csv")

# ================================================================
# 8. PAIRED BLOCK BOOTSTRAP (same method as v2: 1-day blocks, N_BOOT resamples, 95% percentile CI of delta RMSE)
# ================================================================
rng = np.random.default_rng(RANDOM_STATE)
n = len(y_c); nb = int(np.ceil(n / BLOCK)); names = list(TOT.keys())
PM = np.vstack([TOT[k] for k in names]); boot = np.zeros((N_BOOT, len(names)))
for b in range(N_BOOT):
    idx = (rng.integers(0, n - BLOCK + 1, nb)[:, None] + np.arange(BLOCK)).ravel()[:n]
    boot[b] = np.sqrt(((PM[:, idx] - y_c[idx]) ** 2).mean(axis=1))
def boot_table(ref):
    rr = names.index(ref); out = []
    rref = get_metrics(y_c, TOT[ref])[1]
    for i, k in enumerate(names):
        d = boot[:, i] - boot[:, rr]; lo, hi = np.percentile(d, [2.5, 97.5])
        ci = "no" if lo <= 0 <= hi else ("yes (better)" if hi < 0 else "yes (worse)")
        if MODE == "dev":
            role = "exploratory"
        else:
            role = "SECONDARY (pre-specified)" if (ref == "BU final" and k == "Two-stage XGB + floor") else "descriptive"
        out.append({"Model": k, "delta RMSE": get_metrics(y_c, TOT[k])[1] - rref, "CI 2.5%": lo, "CI 97.5%": hi,
                    "CI excludes 0?": ci, "role": role})
    return pd.DataFrame(out).set_index("Model").sort_values("delta RMSE")
bt_bu, bt_dir = boot_table("BU final"), boot_table("Direct XGB")
print("\n" + "=" * 110 + f"\nBLOCK BOOTSTRAP vs 'BU final' (negative delta = better than BU final), {N_BOOT} resamples of 1-day blocks\n" + "=" * 110)
print(bt_bu.to_string()); bt_bu.to_csv(f"two_stage_bootstrap_vs_bu_final_{OUT}.csv")
print("\n" + "=" * 110 + "\nBLOCK BOOTSTRAP vs 'Direct XGB'\n" + "=" * 110)
print(bt_dir.to_string()); bt_dir.to_csv(f"two_stage_bootstrap_vs_direct_{OUT}.csv")
print("\nNOTE: the CIs cover only the sampling variability of the evaluation days (not seeds, not other households/periods) and are not\n"
      "      corrected for multiple comparisons. Only 'Two-stage XGB + floor vs BU final' is the pre-specified comparison of this script.")

# ================================================================
# 9. SEEDS (final mode only): refit stage 1 (OOF + full) and stage 2 with each seed, score on the test set
# ================================================================
if MODE == "final":
    print("\n" + "=" * 110 + f"\nSEED VARIATION over seeds {SEEDS} (test set, tuned parameters fixed)\n" + "=" * 110)
    sd_rows = []
    for s in SEEDS:
        if s == RANDOM_STATE:
            oof_s, te_s = oof_main, te_main
        else:
            oof_s, te_s = stage1(s)
        rs = np.isfinite(oof_s).all(axis=1)
        pr = fp2(np.hstack([X_tr[rs], oof_s[rs]]), Y["direct"][rs], np.hstack([X_te, te_s]), s)
        pr = floor_kw(pr, te_s)
        sd_rows.append({"seed": s, "Two-stage + floor RMSE": get_metrics(y_eval, pr)[1]})
        gc.collect()
    sd = pd.DataFrame(sd_rows).set_index("seed")
    if os.path.exists(V2_SEEDS):
        v2s = pd.read_csv(V2_SEEDS, index_col=0)
        sd = sd.join(v2s[["Direct RMSE", "BU final RMSE"]], how="left")
        sd["Two-stage - BU final"] = sd["Two-stage + floor RMSE"] - sd["BU final RMSE"]
        sd["Two-stage - Direct"] = sd["Two-stage + floor RMSE"] - sd["Direct RMSE"]
    print(sd.to_string()); print("\nmean:\n", sd.mean().to_string()); print("\nstd:\n", sd.std().to_string())
    sd.to_csv(f"two_stage_seeds_{OUT}.csv")

# ================================================================
# 10. WRAP UP
# ================================================================
b = bt_bu.loc["Two-stage XGB + floor"]; g = (res.loc["Two-stage XGB + floor", "RMSE"] / ref_rmse - 1) * 100
print(f"\nSUMMARY {TAG} ({MODE}): Two-stage + floor vs BU final = {g:+.2f}% RMSE  (delta {b['delta RMSE']:+.4f} kW, 95% CI [{b['CI 2.5%']:+.4f}, {b['CI 97.5%']:+.4f}], {b['CI excludes 0?']})")
if MODE == "final":
    open(DONE_FLAG, "w").write("final test of the two-stage model evaluated\n")
    print("FINAL TEST EVALUATED. Do not change the two-stage design based on these numbers.")
else:
    json.dump({"tag": TAG, "stage2_params": p2, "stage1_params": {g_: v2_cache[g_] for g_ in S1}, "floor": True,
               "stage2_training_rows": int(r.sum()), "dev_rows_compared": int(len(y_c))}, open(DEV_DONE, "w"), indent=1)
    print(f"DEV run finished (test set untouched); design frozen in {DEV_DONE}. Next step: MODE=final.")
print(f"\nTotal runtime: {(time.time() - T0) / 60:.1f} min")
