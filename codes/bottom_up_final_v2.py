# -*- coding: utf-8 -*-
"""
FINAL bottom-up experiment  -- v2: development / final-test protocol  (consolidated from buttom1.py / bottom_up_main.py / bottom_up_tests.py)

Final form = BOTTOM-UP:   total_kW = (sub1 + sub2 + sub3) / HOURS + unmetered
  * 4 tuned XGBoost components (sub1, sub2, sub3, unmetered), same search space / trials / folds as before
  * the unmetered model is chosen BY OOF RMSE on the TRAIN set (no test peeking) among:
        base | +extra features | Huber loss | log1p target | average of these
  * controls: Direct XGB, Direct XGB + extras, naive baselines (persistence, same slot yesterday)

Dropped (did not beat bottom-up, or were inconsistent between runs):
  LSTM / two-stage stacks / meta-models (V0-V2), hurdle sub1/sub2, peak-weighted unmet,
  weekday/weekend split, linear stacking, blend with old ensembles.

PROTOCOL (answers the "keep a final test period" request):
  The last 20% of the data is the FINAL TEST. Everything else is the DEVELOPMENT set.
  MODE=dev   : tuning, variant selection and all comparisons use ONLY out-of-fold (OOF) predictions on the development set.
               The test set is never predicted or scored. The chosen unmetered variant is frozen in dev_selection_<TAG>.json.
  MODE=final : reads the frozen selection, refits on the full development set and scores the pre-specified models on the
               test set ONCE (BU final, BU baseline, Direct, Direct+extras, naive). Do not change anything after looking at it.
  Run:  MODE=dev python bottom_up_final_v2.py   ->   MODE=final python bottom_up_final_v2.py
        (resolution: FREQ_MIN=60 or FREQ_MIN=15 as environment variable; in Spyder: os.environ["MODE"]="dev" before running)
  Linear baselines (plain linear regression, Ridge) are part of the pre-specified comparison set.
  Tuned parameters are cached in final_params_<TAG>.json and are shared by both modes (they only ever see the development set).

FREQ_MIN = 60 -> this experiment (next-hour mean active power).  FREQ_MIN = 15 reproduces the old setup.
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
import gc, time, json, os, pickle, warnings
import numpy as np
import pandas as pd
import holidays
import xgboost as xgb
import optuna
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
plt.style.use("dark_background")
pd.set_option("display.max_columns", None); pd.set_option("display.max_rows", None)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
pd.set_option("display.float_format", lambda x: f"{x:.6f}")
T0 = time.time()

# ================================================================
# 0. SETTINGS
# ================================================================
RANDOM_STATE = 42
QUICK = False                  # True = 2 trials everywhere, just to check that the script runs end to end
FREQ_MIN = int(os.environ.get("FREQ_MIN", 60))      # resolution in minutes: 60 or 15  (env var FREQ_MIN overrides)
HORIZON = int(os.environ.get("HORIZON", 1))         # steps ahead; 1 = next window (env var HORIZON overrides)
FOLDS = 4
N_TRIALS = 25
SEEDS = [42, 1, 2, 3, 4]       # 42 = main run; the others measure seed noise
N_BOOT = 500
HUBER_SLOPE = 0.3
RUN_SEEDS = True               # final mode only
RUN_BOOTSTRAP = True
MODE = os.environ.get("MODE", "dev").lower()
assert MODE in ("dev", "final"), "MODE must be 'dev' or 'final'"
if QUICK:
    N_TRIALS, N_BOOT, SEEDS = 2, 50, [42, 1]

assert 1440 % FREQ_MIN == 0 and FREQ_MIN % 15 == 0, "FREQ_MIN must divide 1440 and be a multiple of 15"
HOURS = FREQ_MIN / 60.0               # length of one step in hours (0.25 for 15-min, 1.0 for 60-min)
SPD = 1440 // FREQ_MIN                # steps per day
GAP = HORIZON - 1                     # gap between train/validation folds (0 for HORIZON = 1, as before)
BLOCK = SPD                           # bootstrap block = 1 day
TAG = f"{FREQ_MIN}min_h{HORIZON}" + ("_quick" if QUICK else "")
assert SPD - HORIZON > 0, "HORIZON must be shorter than one day"

DATA_PATH = os.environ.get("POWER_DATA", str(P.POWER_FILE))
DEVICE = os.environ.get("XGB_DEVICE", "cuda")
BASE_XGB = dict(tree_method="hist", device=DEVICE)
OUT = f"{TAG}_{MODE}"                            # suffix of all output files
SEL_FILE = f"dev_selection_{TAG}.json"           # frozen choices made in dev mode
DONE_FLAG = f"final_test_done_{TAG}.flag"
if MODE == "final" and os.path.exists(DONE_FLAG) and os.environ.get("ALLOW_RERUN") != "1":
    raise SystemExit(f"The final test for '{TAG}' was already evaluated ({DONE_FLAG}). Re-running it and acting on the numbers "
                     f"defeats the purpose of a held-out test. Set ALLOW_RERUN=1 only for a technical re-run.")
print("Script version: v2.2 (linear baselines + train/test purge)")
print(f"MODE = {MODE.upper()}  ({'test set is NOT used' if MODE == 'dev' else 'test set evaluated once, selection frozen'})")
CACHE_FILE = f"final_params_{TAG}.json"          # delete to force re-tuning (or paste Optuna results into it)
cache = json.load(open(CACHE_FILE)) if os.path.exists(CACHE_FILE) else {}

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

def get_metrics(y, p):
    return mean_absolute_error(y, p), np.sqrt(mean_squared_error(y, p)), r2_score(y, p)

# ================================================================
# 4. MODEL FACTORY + TUNING (same search space for every model; params cached in JSON)
# ================================================================
def mk(p, seed, objective="reg:squarederror", extra=None):
    return {**p, **BASE_XGB, "objective": objective, "random_state": seed, **(extra or {})}

def fp_reg(p, transform=None, objective="reg:squarederror", extra=None):
    """returns fit_predict(Xa, ya, Xb, seed) -> predictions >= 0"""
    def fp(Xa, ya, Xb, seed=RANDOM_STATE):
        yt = np.log1p(ya) if transform == "log" else ya
        m = xgb.XGBRegressor(**mk(p, seed, objective, extra))
        m.fit(Xa, yt, verbose=False)
        out = m.predict(Xb)
        if transform == "log":
            out = np.expm1(out)
        return np.maximum(out, 0)
    return fp

def fp_linear(alpha=None):
    """linear regression (alpha=None) or Ridge on the base scaled features; predictions >= 0"""
    def fp(Xa, ya, Xb, seed=RANDOM_STATE):
        m = LinearRegression() if alpha is None else Ridge(alpha=alpha)
        m.fit(Xa, ya)
        return np.maximum(m.predict(Xb), 0)
    return fp

def suggest(trial):               # identical search space to the previous scripts
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 450, step=50),
        "max_depth": trial.suggest_int("max_depth", 4, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
        "min_child_weight": trial.suggest_int("min_child_weight", 3, 20),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}

def tune_reg(name, X, y, **kw):
    if name in cache:
        print(f"  [{name}] params from cache"); return cache[name]
    cv = TimeSeriesSplit(n_splits=FOLDS, gap=GAP)
    def obj(trial):
        fp = fp_reg(suggest(trial), **kw)
        return np.mean([mean_squared_error(y[va], fp(X[tr], y[tr], X[va])) for tr, va in cv.split(X)])
    s = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    s.optimize(obj, n_trials=N_TRIALS)
    print(f"  [{name}] best CV RMSE = {np.sqrt(s.best_value):.6f}")
    cache[name] = s.best_params; json.dump(cache, open(CACHE_FILE, "w"), indent=1)
    return cache[name]

# ================================================================
# 5. COMPONENTS: OOF on train + prediction on test
# ================================================================
tscv = TimeSeriesSplit(n_splits=FOLDS, gap=GAP)
VAR = {}
def add(name, group, fp, Xtr, Xte):
    y = Y[group]; oof = np.full(len(Xtr), np.nan)
    for tr, va in tscv.split(Xtr):
        oof[va] = fp(Xtr[tr], y[tr], Xtr[va])
    VAR[name] = dict(group=group, oof=oof, te=(fp(Xtr, y, Xte) if MODE == "final" else None), fp=fp, Xtr=Xtr, Xte=Xte)
    gc.collect()
    print(f"    -> {name} done ({(time.time()-T0)/60:.1f} min elapsed)")

print("\n--- Base components (sub1, sub2, sub3, unmetered) + direct control ---")
P = {}
for g in ("sub1", "sub2", "sub3", "unmet", "direct"):
    P[g] = tune_reg(g, X_tr, Y[g])
    add(f"{g} | base", g, fp_reg(P[g]), X_tr, X_te)

print("\n--- Unmetered variants (the only component where variants helped) ---")
p = tune_reg("unmet_ex", X_tr_ex, Y["unmet"]);                                   add("unmet | +extra features", "unmet", fp_reg(p), X_tr_ex, X_te_ex)
hub = dict(objective="reg:pseudohubererror", extra={"huber_slope": HUBER_SLOPE})
p = tune_reg("unmet_huber", X_tr, Y["unmet"], **hub);                            add("unmet | Huber loss", "unmet", fp_reg(p, **hub), X_tr, X_te)
p = tune_reg("unmet_log", X_tr, Y["unmet"], transform="log");                    add("unmet | log1p target", "unmet", fp_reg(p, transform="log"), X_tr, X_te)

print("\n--- Direct control with extras (fair control for the extra features) ---")
p = tune_reg("direct_ex", X_tr_ex, Y["direct"]);                                 add("direct | +extra features", "direct", fp_reg(p), X_tr_ex, X_te_ex)

print("\n--- Linear baselines (same features, same folds; Ridge alpha chosen on the development folds only) ---")
if "ridge_alpha" not in cache:
    cv_r = TimeSeriesSplit(n_splits=FOLDS, gap=GAP)
    grid = [1e-3, 1e-2, 1e-1, 1, 10, 100]
    sc = {a: np.mean([mean_squared_error(Y["direct"][va], fp_linear(a)(X_tr[tr], Y["direct"][tr], X_tr[va])) for tr, va in cv_r.split(X_tr)]) for a in grid}
    cache["ridge_alpha"] = {"alpha": min(sc, key=sc.get)}; json.dump(cache, open(CACHE_FILE, "w"), indent=1)
    print(f"  [ridge] CV RMSE by alpha: " + ", ".join(f"{a:g}: {np.sqrt(v):.4f}" for a, v in sc.items()))
print(f"  [ridge] alpha = {cache['ridge_alpha']['alpha']}")
add("direct | Linear regression", "direct", fp_linear(None), X_tr, X_te)
add("direct | Ridge", "direct", fp_linear(cache["ridge_alpha"]["alpha"]), X_tr, X_te)

um_names = [n for n, v in VAR.items() if v["group"] == "unmet"]
AVG = "unmet | average of variants"
VAR[AVG] = dict(group="unmet", oof=np.mean([VAR[n]["oof"] for n in um_names], axis=0),
                te=(np.mean([VAR[n]["te"] for n in um_names], axis=0) if MODE == "final" else None))

# ================================================================
# 6. EVALUATION SET
#    dev   : OOF predictions on the development set (test untouched)
#    final : the test set
# ================================================================
valid = np.ones(len(X_tr), dtype=bool)
for v in VAR.values():
    valid &= np.isfinite(v["oof"])
S = ("sub1 | base", "sub2 | base", "sub3 | base")

def ev(name):                       # predictions of a variant on the evaluation set
    return VAR[name]["te"] if MODE == "final" else VAR[name]["oof"][valid]
def yev(group):                     # matching targets
    return YT[group] if MODE == "final" else Y[group][valid]
y_eval = yev("direct")
naive_ev = naive_te if MODE == "final" else naive.iloc[:n_tr].iloc[valid]
eval_index = test.index if MODE == "final" else train.index[valid]
print(f"Evaluation set: {'TEST' if MODE == 'final' else 'development OOF'} | rows = {len(y_eval)}")

# ---- selection of the unmetered model: by OOF RMSE on the development set; frozen in dev mode, read in final mode ----
def oof_rmse(n):
    return np.sqrt(mean_squared_error(Y[VAR[n]["group"]][valid], VAR[n]["oof"][valid]))
if MODE == "dev":
    SEL = min([n for n, v in VAR.items() if v["group"] == "unmet"], key=oof_rmse)
    json.dump({"unmet": SEL, "tag": TAG}, open(SEL_FILE, "w"), indent=1)
    print(f"\nUnmetered model selected by OOF RMSE on the development set: '{SEL}'  -> frozen in {SEL_FILE}")
else:
    assert os.path.exists(SEL_FILE), f"{SEL_FILE} not found: run MODE=dev first (the selection must be made before seeing the test set)"
    SEL = json.load(open(SEL_FILE))["unmet"]
    assert SEL in VAR, f"frozen selection '{SEL}' not available"
    print(f"\nUnmetered model FROZEN from the dev run: '{SEL}'")

# ---- component table ----
SHOW = list(dict.fromkeys([*S, "unmet | base", SEL, "direct | base", "direct | +extra features", "direct | Linear regression", "direct | Ridge"])) if MODE == "final" else list(VAR.keys())
rows = []
for n in SHOW:
    g = VAR[n]["group"]; mae, rmse, r2 = get_metrics(yev(g), ev(n))
    lab = "test" if MODE == "final" else "OOF"
    row = {"Variant": n}
    if MODE == "final":
        row["OOF RMSE (dev)"] = oof_rmse(n)
    row.update({f"{lab} MAE": mae, f"{lab} RMSE": rmse, f"{lab} R2": r2})
    rows.append(row)
comp = pd.DataFrame(rows).set_index("Variant")
print("\n" + "=" * 110 + "\nCOMPONENT LEVEL (subs in kWh/step, unmet and direct in kW)\n" + "=" * 110)
print(comp.to_string()); comp.to_csv(f"final_component_results_{OUT}.csv")

# ================================================================
# 7. TOTAL-LOAD PREDICTIONS (kW)
# ================================================================
def bu(cu):
    return (ev(S[0]) + ev(S[1]) + ev(S[2])) / HOURS + ev(cu)

TOT = {"BU baseline": bu("unmet | base")}
if MODE == "dev":                                   # full exploration of the variants only on the development set
    for n in um_names + [AVG]:
        if n != "unmet | base":
            TOT["BU, " + n] = bu(n)
TOT["BU final"] = bu(SEL)
TOT["Direct XGB"] = ev("direct | base")
TOT["Direct XGB + extras"] = ev("direct | +extra features")
TOT["Linear regression"] = ev("direct | Linear regression")
TOT["Ridge"] = ev("direct | Ridge")
for c in naive_ev.columns:
    TOT[c] = naive_ev[c].values

pred_subs_kw = (ev(S[0]) + ev(S[1]) + ev(S[2])) / HOURS
base_rmse = get_metrics(y_eval, TOT["BU baseline"])[1]
rows = []
for k, p in TOT.items():
    mae, rmse, r2 = get_metrics(y_eval, p)
    rows.append({"Model": k, "MAE": mae, "RMSE": rmse, "R2": r2,
                 "RMSE vs BU baseline %": (rmse / base_rmse - 1) * 100, "% pred < pred_subs": np.mean(p < pred_subs_kw) * 100})
res = pd.DataFrame(rows).set_index("Model").sort_values("RMSE")
print("\n" + "=" * 110 + f"\nTOTAL LOAD RESULTS ({'TEST' if MODE == 'final' else 'development OOF'}, kW, {FREQ_MIN}-min resolution), sorted by RMSE\n" + "=" * 110)
print(res.to_string()); res.to_csv(f"final_total_results_{OUT}.csv")

pd.DataFrame(TOT, index=eval_index).assign(actual=y_eval).to_csv(f"final_predictions_{OUT}.csv")
with open(f"final_checkpoint_{OUT}.pkl", "wb") as f:
    pickle.dump({"TOT": TOT, "y_eval": y_eval, "index": eval_index, "SEL": SEL, "MODE": MODE, "cache": cache}, f)

# ================================================================
# 8. PAIRED BLOCK BOOTSTRAP (block = 1 day) - how "significant" is computed:
#    resample whole days with replacement (same days for every model = paired), recompute RMSE per model,
#    delta = RMSE(model) - RMSE(reference); 95% percentile CI over N_BOOT resamples; "significant" = CI excludes 0.
#    Limits: covers only sampling variability of the evaluation days; not tuning/seed noise (see seed table), no multiple-comparison correction.
#    In final mode only the pre-specified comparison "BU final vs Direct XGB" is PRIMARY; every other row is descriptive.
# ================================================================
bt_base = bt_dir = None
if RUN_BOOTSTRAP:
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_eval); nb = int(np.ceil(n / BLOCK)); names = list(TOT.keys())
    PM = np.vstack([TOT[k] for k in names]); boot = np.zeros((N_BOOT, len(names)))
    for b in range(N_BOOT):
        idx = (rng.integers(0, n - BLOCK + 1, nb)[:, None] + np.arange(BLOCK)).ravel()[:n]
        boot[b] = np.sqrt(((PM[:, idx] - y_eval[idx]) ** 2).mean(axis=1))
    def boot_table(ref):
        r = names.index(ref); out = []
        ref_rmse = get_metrics(y_eval, TOT[ref])[1]
        for i, k in enumerate(names):
            d = boot[:, i] - boot[:, r]; lo, hi = np.percentile(d, [2.5, 97.5])
            ci = "no" if lo <= 0 <= hi else ("yes (better)" if hi < 0 else "yes (worse)")
            role = "PRIMARY" if (MODE == "final" and ref == "Direct XGB" and k == "BU final") else ("descriptive" if MODE == "final" else "exploratory")
            out.append({"Model": k, "delta RMSE": get_metrics(y_eval, TOT[k])[1] - ref_rmse, "CI 2.5%": lo, "CI 97.5%": hi,
                        "CI excludes 0?": ci, "role": role})
        return pd.DataFrame(out).set_index("Model").sort_values("delta RMSE")
    bt_base, bt_dir = boot_table("BU baseline"), boot_table("Direct XGB")
    print("\n" + "=" * 110 + f"\nBLOCK BOOTSTRAP vs 'BU baseline' (negative delta = better), {N_BOOT} resamples of 1-day blocks\n" + "=" * 110)
    print(bt_base.to_string()); bt_base.to_csv(f"final_bootstrap_vs_bu_baseline_{OUT}.csv")
    print("\n" + "=" * 110 + "\nBLOCK BOOTSTRAP vs 'Direct XGB'  (decomposition effect)\n" + "=" * 110)
    print(bt_dir.to_string()); bt_dir.to_csv(f"final_bootstrap_vs_direct_{OUT}.csv")
    print("\nNOTE: many variants are compared and the CIs are not corrected for it. Differences between BU variants of ~0.1-0.3% are of the\n"
          "      same size as seed noise: treat them as 'no difference' unless the final-mode seed table says otherwise.")

# ================================================================
# 9. BIAS BY LOAD LEVEL (peak underestimation)
# ================================================================
bins = [0, 0.5, 1, 2, 3, 4, np.inf]; labels = ["0-0.5", "0.5-1", "1-2", "2-3", "3-4", "4+"]
cat = pd.cut(y_eval, bins=bins, labels=labels, right=False)
bias_models = ["BU baseline", "BU final", "Direct XGB"]
bias_rows = []
for k in bias_models:
    g = pd.DataFrame({"e": y_eval - TOT[k], "cat": cat}).groupby("cat", observed=True)["e"]
    for lab, s in g:
        bias_rows.append({"Model": k, "actual kW": lab, "n": len(s), "mean error": s.mean(), "RMSE": np.sqrt((s ** 2).mean())})
bias = pd.DataFrame(bias_rows)
print("\n" + "=" * 110 + "\nBIAS BY LOAD LEVEL (positive mean error = underestimation)\n" + "=" * 110)
print(bias.pivot(index="actual kW", columns="Model", values="mean error").reindex(labels).to_string())
print(bias.pivot(index="actual kW", columns="Model", values="RMSE").reindex(labels).to_string())
print(bias.groupby("actual kW", observed=True)["n"].first().reindex(labels).to_string())
bias.to_csv(f"final_bias_by_load_{OUT}.csv", index=False)

# ================================================================
# 10. SEED NOISE (final mode only: refits every model with each seed on the full development set, scores on test)
# ================================================================
sd = None
if RUN_SEEDS and MODE == "final":
    print("\n" + "=" * 110 + f"\nSEED VARIATION over seeds {SEEDS} (test set, tuned params fixed)\n" + "=" * 110)
    seed_cache = {}
    def te_seed(name, s):
        if (name, s) not in seed_cache:
            if name == AVG:
                seed_cache[(name, s)] = np.mean([te_seed(n, s) for n in um_names], axis=0)
            elif s == RANDOM_STATE:
                seed_cache[(name, s)] = VAR[name]["te"]
            else:
                v = VAR[name]; seed_cache[(name, s)] = v["fp"](v["Xtr"], Y[v["group"]], v["Xte"], seed=s)
        return seed_cache[(name, s)]
    def bu_seed(cu, s):
        return (te_seed(S[0], s) + te_seed(S[1], s) + te_seed(S[2], s)) / HOURS + te_seed(cu, s)
    seed_rows = []
    for s in SEEDS:
        seed_rows.append({"seed": s,
                          "Direct RMSE": get_metrics(y_eval, te_seed("direct | base", s))[1],
                          "BU baseline RMSE": get_metrics(y_eval, bu_seed("unmet | base", s))[1],
                          "BU final RMSE": get_metrics(y_eval, bu_seed(SEL, s))[1]})
        gc.collect()
    sd = pd.DataFrame(seed_rows).set_index("seed")
    sd["BU final - Direct"] = sd["BU final RMSE"] - sd["Direct RMSE"]
    sd["BU final - BU baseline"] = sd["BU final RMSE"] - sd["BU baseline RMSE"]
    print(sd.to_string()); print("\nmean:\n", sd.mean().to_string()); print("\nstd:\n", sd.std().to_string())
    sd.to_csv(f"final_seed_variation_{OUT}.csv")

# ================================================================
# 11. PLOTS
# ================================================================
best = res["RMSE"].idxmin(); print(f"\nBest model by RMSE on this evaluation set: {best}   |   frozen/OOF-selected: BU final (unmet = {SEL})")
o = res["RMSE"].sort_values()
cols = ["gold" if k == "BU final" else ("limegreen" if k.startswith("BU") else ("tomato" if k.startswith("Direct") else "grey")) for k in o.index]
fig, ax = plt.subplots(figsize=(11, 7)); ax.barh(o.index[::-1], o.values[::-1], color=cols[::-1])
ax.set_xlim(o.min() * 0.97, o.max() * 1.01)
for i, v in enumerate(o.values[::-1]):
    ax.text(v, i, f" {v:.4f}", va="center", fontsize=8)
ax.set(title=f"RMSE ({'TEST' if MODE == 'final' else 'dev OOF'}), {FREQ_MIN}-min resolution (lower is better)", xlabel="RMSE [kW]")
plt.tight_layout(); fig.savefig(f"final_plot1_rmse_{OUT}.png", dpi=150); plt.show()

window = min(7 * SPD, len(y_eval))
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(y_eval[:window], label="Actual", color="cyan", linewidth=1.6)
ax.plot(TOT["Direct XGB"][:window], label="Direct XGB", color="tomato", alpha=0.7, linestyle=":")
ax.plot(TOT["BU final"][:window], label="BU final", color="limegreen", alpha=0.85, linestyle="--")
ax.set(title=f"Actual vs prediction (first 7 days of the evaluation set, {FREQ_MIN}-min steps)", xlabel=f"{FREQ_MIN}-minute time step", ylabel="Active power (kW)")
ax.legend(); plt.tight_layout(); fig.savefig(f"final_plot2_actual_vs_pred_{OUT}.png", dpi=150); plt.show()

fig, ax = plt.subplots(figsize=(10, 6)); w = 0.25
for j, k in enumerate(bias_models):
    s = bias[bias["Model"] == k].set_index("actual kW").reindex(labels)["mean error"]
    ax.bar(np.arange(len(labels)) + j * w, s.values, w, label=k)
ax.axhline(0, color="white", linestyle="--"); ax.set_xticks(np.arange(len(labels)) + w); ax.set_xticklabels(labels)
ax.set(title="Mean error by actual load level (positive = underestimation)", xlabel="Actual load [kW]", ylabel="Actual - Predicted [kW]")
ax.legend(); plt.tight_layout(); fig.savefig(f"final_plot3_bias_{OUT}.png", dpi=150); plt.show()

if bt_dir is not None:
    fig, ax = plt.subplots(figsize=(11, 7)); b = bt_dir; y = np.arange(len(b))
    ax.errorbar(b["delta RMSE"], y, xerr=[b["delta RMSE"] - b["CI 2.5%"], b["CI 97.5%"] - b["delta RMSE"]], fmt="none", ecolor="white", capsize=3, alpha=0.6)
    ax.scatter(b["delta RMSE"], y, c=["limegreen" if s == "yes (better)" else ("tomato" if s == "yes (worse)" else "grey") for s in b["CI excludes 0?"]], zorder=3)
    ax.axvline(0, color="white", linestyle="--"); ax.set_yticks(y); ax.set_yticklabels(b.index, fontsize=8)
    ax.set(title="RMSE difference vs Direct XGB (green = CI excludes 0, better)", xlabel="delta RMSE [kW]  (negative = better)")
    plt.tight_layout(); fig.savefig(f"final_plot4_bootstrap_{OUT}.png", dpi=150); plt.show()

if sd is not None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.boxplot([sd["Direct RMSE"], sd["BU baseline RMSE"], sd["BU final RMSE"]])
    ax.set_xticklabels(["Direct XGB", "BU baseline", "BU final"])
    ax.set(title=f"Seed variation of test RMSE ({len(SEEDS)} seeds)", ylabel="RMSE [kW]")
    plt.tight_layout(); fig.savefig(f"final_plot5_seeds_{OUT}.png", dpi=150); plt.show()

if MODE == "final":
    open(DONE_FLAG, "w").write(f"final test evaluated, selection = {SEL}\n")
    print("\nFINAL TEST EVALUATED. Do not tune or change variants based on these numbers.")
else:
    print(f"\nDEV run finished (test set untouched). Next step: MODE=final python <this script>   (selection frozen in {SEL_FILE})")
print(f"\nTotal runtime: {(time.time() - T0) / 60:.1f} min")
