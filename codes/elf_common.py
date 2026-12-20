r"""
elf_common.py  -  shared base of the ELF UCI project   (v1.4, 2026-12-08: + run_protocol, ols_blend_forecast, model_fp, make_sequences, sub3 standby fix)
=========================================================================
Save as:  ELF_UCI_Household\codes\elf_common.py   (next to paths.py)
Used by every numbered script:   import elf_common as C

What lives here (and ONLY here, so every experiment uses exactly the same data, split and scores):
    CONFIGS                     the forecasting tasks: "15x1", "60x1", "15x4"  (resolution min x horizon steps)
    read_raw_minutes()          raw 1-min file -> cleaned minutes (removed months, filled-minute flag, Unmetered_Load)
    build_bins()                minutes -> 15/60-min bins on a COMPLETE time grid (removed months stay as NaN rows)
    build_weather()             hourly weather -> the same grid, causal (an hour's value is used only from that hour on)
    save_table() / load_table() prepared files (parquet if pyarrow is installed, otherwise pickle)
    make_dataset()              bins -> 2D table: features X, targets Y, naive forecasts, row info  (the v1 feature set
                                is the one of the old final pipeline: 35 statistics, calendar, energy, lags/rolling)
    split_dev_final()           fixed final test period (FINAL_TEST_START), purge before it
    time_folds()                forward-chaining folds INSIDE the development set (for tuning / OOF)
    metrics()                   MAE, RMSE, R2, CVRMSE, NRMSE, bias
    block_bootstrap()           paired day-block bootstrap of the RMSE difference of two forecasts
    log_result()                writes one row to results\leaderboard.csv (same key -> replaced, never duplicated)
    out_dir()                   results\<script name>\ for the files of a script
    run_protocol()              THE evaluation (v1.1): dev_oof (forward folds) + final (fit on all dev, test once), any model
    ols_blend_forecast()        the best simple rule of 03 (v1.1), the reference every model is compared with
    model_fp('ridge'|'gbm')     the two baseline models of 05 with their fixed settings (v1.2)
    make_sequences(), windows() 3D input for sequence models: windows of the last L bins x channels (v1.3)
    SUB3_STANDBY_FIX            (v1.4) minutes where Sub_metering_3 reads exactly 1 Wh are standby of a device that appears
                                from April 2008 on (never in 2007 or Nov 2008 - Mar 2009): that 1 Wh is moved from sub3 to the
                                unmetered load. The TOTAL is unchanged; sub3 then means "water heater / AC actually running"
                                in every year. The un-fixed bins are kept as bins_<res>min_rawsub3 (make_dataset(raw_sub3=True)).

Conventions (Veit et al. 2014): resolution = length of a bin; the value of a bin = MEAN power in it (kW).
A row stamped t holds information up to the END of bin [t, t+res). The target of config "R x H" is the mean power
of the bin that starts at t + H*res.  15x1 = next 15 min | 60x1 = next hour | 15x4 = the 15-min bin one hour ahead.
Sub-meter targets are ENERGY per bin (kWh), as in the old pipeline; kW = kWh / hours_per_bin.

Changes vs the old final pipeline (bottom_up_final_v2.py), on purpose:
    * complete time grid: lags/rolling never jump over the removed months (old: 193 rows did, at 15 min)
    * one fixed final test period for all configs (old: last 20% of the rows of each config separately)
    * Global_intensity is kept in the prepared bins (for the physics scripts) but is NOT in the v1 feature set
Everything else (cleaning, statistics, lags in hours, targets, unmetered definition) is the same.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import paths as P

VERSION = "1.4"

# ------------------------------------------------------------------------------------------------ settings
CONFIGS = {                       # name: (resolution in minutes, horizon in steps)
    "15x1": (15, 1),              # next 15 minutes
    "60x1": (60, 1),              # next hour, hourly data
    "15x4": (15, 4),              # the 15-min bin one hour ahead (optional third config)
}
MAIN_CONFIGS = ["15x1", "60x1"]
REMOVED_MONTHS = ["2006-12", "2008-08", "2010-11"]       # incomplete / anomalous months (same as before)
FINAL_TEST_START = pd.Timestamp("2010-02-01 00:00")      # final test = 2010-02-01 .. 2010-10-31 (273 days), never used for choices
STAT_COLS = ["Global_active_power", "Global_reactive_power", "Unmetered_Load",
             "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Voltage"]
EXTRA_STAT_COLS = ["Global_intensity"]                   # in the prepared bins, not in feature set v1
STATS = ["mean", "last", "min", "max", "std"]
LAG_HOURS = [0.25, 0.5, 1, 2, 4, 24, 48]                 # same spans at every resolution
ROLL_HOURS = [1, 2, 4, 24]
LAG_COLS = ["Global_active_power_last", "Global_active_power_mean", "Global_reactive_power_last", "Global_reactive_power_mean",
            "Unmetered_Load_last", "Unmetered_Load_mean", "Sub_metering_1_last", "Sub_metering_1_mean",
            "Sub_metering_2_last", "Sub_metering_2_mean", "Sub_metering_3_last", "Sub_metering_3_mean",
            "Voltage_last", "Voltage_mean"]
WEATHER_COLS = ["temperature_2m", "apparent_temperature", "wind_speed_10m", "relative_humidity_2m", "rain"]
TARGETS = ["active", "sub1", "sub2", "sub3", "unmet"]     # active/unmet in kW, sub1-3 in kWh per bin
RANDOM_STATE = 42
SUB3_STANDBY_FIX = True          # v1.4, see the header
SUB3_STANDBY_WH = 1.0


def cfg(name):
    """'15x1' -> dict with everything a script needs to know about the task."""
    res, hor = CONFIGS[name]
    return {"name": name, "res": res, "horizon": hor, "hours": res / 60.0, "spd": 1440 // res,
            "rule": f"{res}min", "gap": hor - 1, "lead_min": hor * res}


# ------------------------------------------------------------------------------------------------ small helpers
def banner(text, ch="="):
    print(f"\n{ch * 100}\n{text}\n{ch * 100}")


def out_dir(script_file):
    """results\\<script name without .py>\\  (created if missing)."""
    d = P.RESULTS_DIR / Path(script_file).stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def _has_pyarrow():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def save_table(df, stem):
    """Save a DataFrame as <stem>.parquet (if pyarrow) or <stem>.pkl. Returns the path."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    if _has_pyarrow():
        path = stem.with_suffix(".parquet"); df.to_parquet(path)
    else:
        path = stem.with_suffix(".pkl"); df.to_pickle(path)
    return path


def load_table(stem):
    stem = Path(stem)
    for suf, reader in ((".parquet", pd.read_parquet), (".pkl", pd.read_pickle)):
        if stem.with_suffix(suf).exists():
            return reader(stem.with_suffix(suf))
    raise FileNotFoundError(f"{stem}.parquet / .pkl not found - run 01_build_dataset.py first")


def table_exists(stem):
    return any(Path(stem).with_suffix(s).exists() for s in (".parquet", ".pkl"))


# ------------------------------------------------------------------------------------------------ 1. raw minutes
def apply_sub3_standby_fix(df, verbose=True):
    """Move the 1 Wh standby readings of Sub_metering_3 to the unmetered load (total unchanged). Returns (df, n_minutes)."""
    df = df.copy()
    m = df["Sub_metering_3"] == SUB3_STANDBY_WH
    df.loc[m, "Sub_metering_3"] = 0.0
    unmet = df["Global_active_power"] * (1000.0 / 60.0) - df["Sub_metering_1"] - df["Sub_metering_2"] - df["Sub_metering_3"]
    df["Unmetered_Load"] = unmet.clip(lower=0)
    if verbose:
        per = m.groupby(df.index.year).mean() * 100
        print(f"[sub3 standby fix] {int(m.sum()):,} minutes with sub3 = {SUB3_STANDBY_WH:g} Wh moved to unmetered | share per year: "
              + ", ".join(f"{y} {v:.1f}%" for y, v in per.items()))
    return df, int(m.sum())


def read_raw_minutes(path=None, verbose=True, sub3_standby_fix=None):
    """Raw UCI file -> cleaned 1-min DataFrame + info dict.
    Columns: the 7 measured series + Unmetered_Load (Wh per minute, clipped at 0) + filled (1 = invented minute).
    sub3_standby_fix: None = use SUB3_STANDBY_FIX (v1.4)."""
    path = path or P.POWER_FILE
    t0 = time.time()
    df = pd.read_csv(path, sep=";", na_values=["?", "NaN", ""], low_memory=False)
    n_read = len(df)
    df.index = pd.to_datetime(df.pop("Date") + " " + df.pop("Time"), format="%d/%m/%Y %H:%M:%S")
    df.index.name = "Datetime"
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.strftime("%Y-%m").isin(REMOVED_MONTHS)].copy()
    df["filled"] = df.isna().any(axis=1).astype("int8")
    n_filled = int(df["filled"].sum())
    df = df.ffill().bfill()
    unmet = df["Global_active_power"] * (1000.0 / 60.0) - df["Sub_metering_1"] - df["Sub_metering_2"] - df["Sub_metering_3"]
    neg = float((unmet < 0).mean())
    assert neg < 0.05, "Unmetered formula / data problem"
    df["Unmetered_Load"] = unmet.clip(lower=0)
    fix = SUB3_STANDBY_FIX if sub3_standby_fix is None else sub3_standby_fix
    n_standby = 0
    if fix:
        df, n_standby = apply_sub3_standby_fix(df, verbose)
    info = {"sub3_standby_fix": bool(fix), "sub3_standby_minutes": n_standby, "rows_read": n_read, "rows_kept": len(df), "first": str(df.index.min()), "last": str(df.index.max()),
            "filled_minutes": n_filled, "filled_pct": 100 * n_filled / len(df), "subs_exceed_total_pct": 100 * neg,
            "seconds": round(time.time() - t0, 1)}
    if verbose:
        print(f"[raw] read {n_read:,} rows | kept {len(df):,} after removing {REMOVED_MONTHS} | "
              f"filled minutes {n_filled:,} ({info['filled_pct']:.2f}%) | subs > total {100*neg:.3f}% | {info['seconds']} s")
    return df, info


# ------------------------------------------------------------------------------------------------ 2. bins
def build_bins(minutes, res):
    """Minutes -> bins of `res` minutes on a COMPLETE grid (empty bins = NaN rows, e.g. the removed months).
    Columns: <series>_<stat> for STAT_COLS + EXTRA_STAT_COLS, energy columns, filled_share, has_data."""
    rule = f"{res}min"
    cols = STAT_COLS + [c for c in EXTRA_STAT_COLS if c in minutes.columns]
    b = minutes[cols].resample(rule).agg(STATS)
    b.columns = [f"{c}_{s}" for c, s in b.columns]
    n_min = minutes["Global_active_power"].resample(rule).count()
    b["has_data"] = (n_min == res).astype("int8")             # complete bins only (partial edge bins count as missing)
    b.loc[b["has_data"] == 0, b.columns.drop("has_data")] = np.nan
    hours = res / 60.0
    b["Active_energy_kWh"] = b["Global_active_power_mean"] * hours
    for k in (1, 2, 3):
        b[f"Sub{k}_energy_kWh"] = minutes[f"Sub_metering_{k}"].resample(rule).sum(min_count=1) / 1000.0
    b.loc[b["has_data"] == 0, ["Sub1_energy_kWh", "Sub2_energy_kWh", "Sub3_energy_kWh"]] = np.nan
    b["SubSum_energy_kWh"] = b["Sub1_energy_kWh"] + b["Sub2_energy_kWh"] + b["Sub3_energy_kWh"]
    b["Reactive_energy_kVArh"] = b["Global_reactive_power_mean"] * hours
    b["filled_share"] = minutes["filled"].resample(rule).mean()
    full = pd.date_range(b.index.min(), b.index.max(), freq=rule)
    return b.reindex(full).rename_axis("Datetime")


def build_weather(index, res, path=None):
    """Hourly weather (UTC) -> local time (Europe/Paris, as the old pipeline) -> the bin grid, causal:
    the value of hour h is used for every bin from h until the next hour. Columns get the prefix wx_."""
    path = path or P.WEATHER_FILE
    w = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    idx = w.index.tz_convert("Europe/Paris") if w.index.tz is not None else w.index.tz_localize("UTC").tz_convert("Europe/Paris")
    w.index = idx.tz_localize(None)
    w = w[~w.index.duplicated(keep="first")][WEATHER_COLS]
    w = w.resample(f"{res}min").ffill() if res < 60 else w.resample(f"{res}min").asfreq().ffill()
    out = w.reindex(index).ffill(limit=2)
    out.columns = ["wx_" + c for c in out.columns]
    return out


# ------------------------------------------------------------------------------------------------ 3. 2D dataset
def _h2s(h, res):
    return int(round(h * 60 / res))


def bins_stem(res, raw_sub3=False):
    """Path stem of the prepared bins. raw_sub3=True -> the version WITHOUT the v1.4 sub3 standby fix."""
    return P.PREPARED_DIR / (f"bins_{res}min" + ("_rawsub3" if raw_sub3 else ""))


_CHECKED = []


def check_prepared():
    """Warn (once per session) if the prepared bins were built with other settings than this elf_common (e.g. before v1.4)."""
    if _CHECKED:
        return
    _CHECKED.append(True)
    f = P.PREPARED_DIR / "prepared_info.json"
    if not f.exists():
        print("[warning] data\\prepared was built before elf_common v1.4 (no sub3 standby fix) -> run 01_build_dataset.py with OVERWRITE = True")
        return
    info = json.loads(f.read_text())
    if bool(info.get("sub3_standby_fix")) != bool(SUB3_STANDBY_FIX):
        print(f"[warning] prepared bins: sub3_standby_fix = {info.get('sub3_standby_fix')}, elf_common: {SUB3_STANDBY_FIX} -> re-run 01")


def make_dataset(config, weather=False, extras=False, verbose=True, raw_sub3=False):
    """Prepared bins -> the 2D modelling table of a config.
    Returns dict: X (features), Y (targets: active kW, sub1-3 kWh, unmet kW), naive (forecasts that need no training),
                  info (row facts: filled_target), cfg, feature groups.
    Rows: only where every feature and every target exists (no NaN), on the complete grid -> no jumps over gaps."""
    c = cfg(config)
    res, H, hours, spd = c["res"], c["horizon"], c["hours"], c["spd"]
    if not raw_sub3:
        check_prepared()
    b = load_table(bins_stem(res, raw_sub3))
    lags = sorted({_h2s(h, res) for h in LAG_HOURS if h * 60 >= res})
    rolls = sorted({max(_h2s(h, res), 2) for h in ROLL_HOURS})

    stat_cols = [f"{s}_{st}" for s in STAT_COLS for st in STATS]
    X = b[stat_cols].copy()
    t = b.index
    mod = t.hour * 60 + t.minute
    X["Time_sin"], X["Time_cos"] = np.sin(2 * np.pi * mod / 1440.0), np.cos(2 * np.pi * mod / 1440.0)
    X["DayOfWeek_sin"], X["DayOfWeek_cos"] = np.sin(2 * np.pi * t.dayofweek / 7.0), np.cos(2 * np.pi * t.dayofweek / 7.0)
    X["DayOfYear_sin"], X["DayOfYear_cos"] = np.sin(2 * np.pi * t.dayofyear / 365.25), np.cos(2 * np.pi * t.dayofyear / 365.25)
    try:
        import holidays
        fr = holidays.France(years=range(t.year.min(), t.year.max() + 1))
        X["Is_Holiday"] = np.isin(t.date, list(fr.keys())).astype(int)
    except ImportError:
        print("[warning] package 'holidays' not installed -> Is_Holiday = 0  (pip install holidays)")
        X["Is_Holiday"] = 0
    X["Is_Weekend"] = (t.dayofweek >= 5).astype(int)
    for col in ["Active_energy_kWh", "Sub1_energy_kWh", "Sub2_energy_kWh", "Sub3_energy_kWh", "SubSum_energy_kWh", "Reactive_energy_kVArh"]:
        X[col] = b[col]
    groups = {"statistics": stat_cols, "calendar": list(X.columns[len(stat_cols):len(stat_cols) + 8]),
              "energy": ["Active_energy_kWh", "Sub1_energy_kWh", "Sub2_energy_kWh", "Sub3_energy_kWh", "SubSum_energy_kWh", "Reactive_energy_kVArh"]}
    hist = {}
    for col in LAG_COLS:
        for L in lags:
            hist[f"{col}_lag_{L}"] = b[col].shift(L)
        for w in rolls:
            r = b[col].shift(1).rolling(window=w, min_periods=w)
            hist[f"{col}_roll_mean_{w}"] = r.mean()
            hist[f"{col}_roll_std_{w}"] = r.std()
    hist = pd.DataFrame(hist, index=b.index)
    X = pd.concat([X, hist], axis=1)
    groups["lags_rolling"] = list(hist.columns)

    if weather:
        wx = build_weather(b.index, res)
        X = pd.concat([X, wx], axis=1)
        groups["weather"] = list(wx.columns)
    if extras:          # the '+extras' set of the old pipeline (same slot 1/2/7 days back, longer windows)
        ex = {}
        for nm, col in [("um", "Unmetered_Load_mean"), ("ga", "Global_active_power_mean"), ("s1", "Sub_metering_1_mean"),
                        ("s2", "Sub_metering_2_mean"), ("s3", "Sub_metering_3_mean")]:
            for k in (1, 2, 7):
                ex[f"ex_{nm}_lag_{k}d"] = b[col].shift(k * spd - H)
        um = b["Unmetered_Load_mean"].shift(1)
        ex["ex_um_roll_mean_2d"] = um.rolling(2 * spd, min_periods=2 * spd).mean()
        ex["ex_um_roll_mean_7d"] = um.rolling(7 * spd, min_periods=7 * spd).mean()
        ex["ex_um_roll_q10_1d"] = um.rolling(spd, min_periods=spd).quantile(0.1)
        ex["ex_um_roll_max_1d"] = um.rolling(spd, min_periods=spd).max()
        ex = pd.DataFrame(ex, index=b.index)
        X = pd.concat([X, ex], axis=1)
        groups["extras"] = list(ex.columns)

    Y = pd.DataFrame({"active": b["Global_active_power_mean"].shift(-H),
                      "sub1": b["Sub1_energy_kWh"].shift(-H), "sub2": b["Sub2_energy_kWh"].shift(-H),
                      "sub3": b["Sub3_energy_kWh"].shift(-H)}, index=b.index)
    Y["unmet"] = (Y["active"] - (Y["sub1"] + Y["sub2"] + Y["sub3"]) / hours).clip(lower=0)
    ga = b["Global_active_power_mean"]
    naive = pd.DataFrame({"naive_persistence": ga,                                   # last known bin
                          "naive_same_slot_yesterday": ga.shift(spd - H),           # the target bin, one day earlier
                          "naive_same_slot_last_week": ga.shift(7 * spd - H)}, index=b.index)
    info = pd.DataFrame({"filled_target": (b["filled_share"].shift(-H) > 0).astype("int8")}, index=b.index)

    core = X.drop(columns=groups.get("extras", [])).notna().all(axis=1) & Y.notna().all(axis=1)
    keep = core & naive["naive_persistence"].notna()
    X, Y, naive, info = X[keep], Y[keep], naive[keep], info[keep]
    if verbose:
        n_bins = int(b["has_data"].sum())
        print(f"[{config}] res {res} min, horizon {H} step(s) = {H*res} min ahead | bins with data {n_bins:,} | rows {len(X):,} "
              f"(lost to lags/targets/gaps {n_bins - len(X):,}) | features {X.shape[1]} "
              + " + ".join(f"{k} {len(v)}" for k, v in groups.items()))
    return {"X": X, "Y": Y, "naive": naive, "info": info, "cfg": c, "groups": groups}


# ------------------------------------------------------------------------------------------------ 4. split
def split_dev_final(index, config):
    """Boolean masks (dev, final). Final test = rows from FINAL_TEST_START on.
    Purge: development rows whose target bin lies after the test start are dropped (only matters for horizon > 1)."""
    c = cfg(config)
    final = index >= FINAL_TEST_START
    purge_from = FINAL_TEST_START - pd.Timedelta(minutes=c["res"] * c["gap"])
    dev = index < purge_from
    return np.asarray(dev), np.asarray(final)


def time_folds(n_dev, config, n_folds=4):
    """Forward-chaining folds inside the development set (sklearn TimeSeriesSplit, gap = horizon - 1)."""
    from sklearn.model_selection import TimeSeriesSplit
    return list(TimeSeriesSplit(n_splits=n_folds, gap=cfg(config)["gap"]).split(np.arange(n_dev)))


# ------------------------------------------------------------------------------------------------ 5. scores
def metrics(y, p):
    """MAE, RMSE (kW), R2, CVRMSE % (RMSE / mean), NRMSE % (RMSE / (max - min) of the actuals), bias (mean p - y)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    rmse = float(np.sqrt(np.mean(e ** 2)))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": rmse, "R2": 1 - float(np.sum(e ** 2)) / ss_tot if ss_tot > 0 else np.nan,
            "CVRMSE_pct": float(100 * rmse / y.mean()), "NRMSE_pct": float(100 * rmse / (y.max() - y.min())), "bias": float(e.mean())}


def block_bootstrap(y, pa, pb, block, n_boot=1000, seed=RANDOM_STATE):
    """Paired block bootstrap (blocks of `block` consecutive rows, e.g. one day) of the RMSE change of a vs b in %.
    Returns dict: change_pct (point), ci_low, ci_high, p_a_better (share of resamples where a < b)."""
    y, pa, pb = (np.asarray(v, float) for v in (y, pa, pb))
    ea, eb = (pa - y) ** 2, (pb - y) ** 2
    nb = len(y) // block
    A = ea[: nb * block].reshape(nb, block).sum(1)
    B = eb[: nb * block].reshape(nb, block).sum(1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nb, size=(n_boot, nb))
    ch = 100 * (np.sqrt(A[idx].sum(1) / B[idx].sum(1)) - 1)
    point = 100 * (np.sqrt(ea.mean() / eb.mean()) - 1)
    return {"change_pct": float(point), "ci_low": float(np.percentile(ch, 2.5)), "ci_high": float(np.percentile(ch, 97.5)),
            "p_a_better": float((ch < 0).mean())}


def log_result(script, config, model, split, y, p, notes="", **extra):
    """One row in results\\leaderboard.csv. Key = (script, config, model, split): a new run replaces the old row.
    split: 'dev_oof' (out-of-fold on the development set), 'dev_holdout', 'final' (the test set)."""
    row = {"script": Path(script).stem, "config": config, "model": model, "split": split, "n": len(y), **metrics(y, p),
           "notes": notes, "common_version": VERSION, "date": time.strftime("%Y-%m-%d %H:%M"), **extra}
    P.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lb = pd.read_csv(P.LEADERBOARD) if P.LEADERBOARD.exists() else pd.DataFrame()
    if len(lb):
        same = (lb["script"] == row["script"]) & (lb["config"] == config) & (lb["model"] == model) & (lb["split"] == split)
        lb = lb[~same]
    lb = pd.concat([lb, pd.DataFrame([row])], ignore_index=True)
    lb.to_csv(P.LEADERBOARD, index=False)
    return row


# ------------------------------------------------------------------------------------------------ 6. protocol (v1.1)
def run_protocol(fit_predict, X, y, config, n_folds=4, label="", verbose=True):
    """THE evaluation protocol of the project, for any model.
    fit_predict(X_train, y_train, X_pred) -> predictions (numpy).  X, y: the rows of make_dataset (DataFrame / Series).
      dev_oof : forward-chaining folds inside the development set -> out-of-fold predictions for folds 2..n+1
      final   : fit on the WHOLE development set, predict the final test once
    Returns dict(oof=Series on the dev rows that have an OOF prediction, final=Series on the final rows, seconds)."""
    dev, fin = split_dev_final(X.index, config)
    Xd, yd = X[dev], y[dev]
    oof = pd.Series(np.nan, index=Xd.index)
    t0 = time.time()
    for k, (tr, te) in enumerate(time_folds(len(Xd), config, n_folds), 1):
        oof.iloc[te] = fit_predict(Xd.iloc[tr], yd.iloc[tr], Xd.iloc[te])
        if verbose:
            print(f"      {label} fold {k}/{n_folds}: train {len(tr):,} -> predict {len(te):,}  ({time.time() - t0:.0f} s)")
    final = pd.Series(fit_predict(Xd, yd, X[fin]), index=X.index[fin])
    if verbose:
        print(f"      {label} final fit on {len(Xd):,} dev rows -> {len(final):,} test rows  ({time.time() - t0:.0f} s)")
    return {"oof": oof.dropna(), "final": final, "seconds": time.time() - t0}


def ols_blend_forecast(d, train_index, predict_index):
    """The best simple rule of 03: least squares on persistence + profile_week + mean of the 4 same weekdays,
    fitted on the rows `train_index` (target known there) and applied to `predict_index`.
    Rows without 4 weeks of history fall back to persistence. d = output of make_dataset."""
    c = d["cfg"]
    b = load_table(P.PREPARED_DIR / f"bins_{c['res']}min")["Global_active_power_mean"]
    spd, H = c["spd"], c["horizon"]
    y = d["Y"]["active"]
    m4 = pd.concat([b.shift(k * 7 * spd - H) for k in (1, 2, 3, 4)], axis=1).mean(axis=1, skipna=False).reindex(y.index)
    tt = y.index + np.timedelta64(int(c["lead_min"]), "m")
    key = pd.Series(tt.dayofweek * 1440 + tt.hour * 60 + tt.minute, index=y.index)
    prof = y.loc[train_index].groupby(key.loc[train_index]).mean()
    pw = key.map(prof).fillna(y.loc[train_index].mean())
    pers = d["naive"]["naive_persistence"]
    A = pd.DataFrame({"p": pers, "w": pw, "m": m4, "c": 1.0})
    At = A.loc[train_index].dropna()
    coef, *_ = np.linalg.lstsq(At.values, y.loc[At.index].values, rcond=None)
    out = A.loc[predict_index].values @ coef
    nan = np.isnan(out)
    out[nan] = pers.loc[predict_index].values[nan]
    return pd.Series(out, index=predict_index)


# ------------------------------------------------------------------------------------------------ 7. baseline models (v1.2)
RIDGE_ALPHA = 1.0
GBM_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0)


def gbm_name():
    try:
        import lightgbm  # noqa: F401
        return "lgbm"
    except ImportError:
        return "histgb"


def model_fp(kind, **params):
    """fit_predict functions of the two baseline models of 05 (fixed settings, no tuning), for run_protocol.
    kind: 'ridge' | 'gbm' (LightGBM, or scikit-learn HistGradientBoosting if lightgbm is missing).
    The data are passed WITH column names (avoids the LightGBM/sklearn feature-name warning)."""
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        alpha = params.get("alpha", RIDGE_ALPHA)

        def fp(Xa, ya, Xb):
            return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(Xa, ya).predict(Xb)
        return fp
    if kind == "gbm":
        p = {**GBM_PARAMS, **params}
        if gbm_name() == "lgbm":
            import lightgbm as lgb

            def fp(Xa, ya, Xb):
                m = lgb.LGBMRegressor(**p, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
                return m.fit(Xa, ya).predict(Xb)
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor

            def fp(Xa, ya, Xb):
                m = HistGradientBoostingRegressor(max_iter=p["n_estimators"], learning_rate=p["learning_rate"],
                                                  max_leaf_nodes=p["num_leaves"], min_samples_leaf=p["min_child_samples"],
                                                  l2_regularization=p["reg_lambda"], early_stopping=False, random_state=RANDOM_STATE)
                return m.fit(Xa, ya).predict(Xb)
        return fp
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ 8. 3D sequences (v1.3)
# The 2D table squeezes the past into columns (lags, rolling). A sequence model instead gets the RAW recent history:
# for the row stamped t, a window of the last L bins (t-L+1 .. t), each bin described by a few channels.
# Shape: (samples, L, channels)  ->  what an LSTM / 1D-CNN expects.
SEQ_CHANNELS = ["active_mean", "active_last", "active_max", "reactive_mean", "voltage_mean",
                "sub1_kw", "sub2_kw", "sub3_kw", "unmet_kw", "tod_sin", "tod_cos", "dow_sin", "dow_cos"]


def make_sequences(config, lookback, channels=None, verbose=True):
    """Everything a sequence model needs, WITHOUT building the (samples, L, C) array in memory:
        A        float32 array (grid bins, channels) on the complete grid; NaN where a bin has no data
        pos      position in A of the LAST bin of each sample's window (= the row stamp t)
        index    timestamps of the samples (a subset of the make_dataset rows: windows with a gap are dropped)
        y        target (total active power at t + horizon, kW), as in make_dataset
        lookback, channels, cfg
    window of sample k = A[pos[k] - lookback + 1 : pos[k] + 1]   (see windows())"""
    c = cfg(config)
    channels = channels or SEQ_CHANNELS
    b = load_table(P.PREPARED_DIR / f"bins_{c['res']}min")
    h = c["hours"]
    t = b.index
    mod = t.hour * 60 + t.minute
    allc = pd.DataFrame({
        "active_mean": b["Global_active_power_mean"], "active_last": b["Global_active_power_last"],
        "active_max": b["Global_active_power_max"], "reactive_mean": b["Global_reactive_power_mean"],
        "voltage_mean": b["Voltage_mean"],
        "sub1_kw": b["Sub1_energy_kWh"] / h, "sub2_kw": b["Sub2_energy_kWh"] / h, "sub3_kw": b["Sub3_energy_kWh"] / h,
        "unmet_kw": b["Unmetered_Load_mean"] * 60 / 1000.0,
        "tod_sin": np.sin(2 * np.pi * mod / 1440.0), "tod_cos": np.cos(2 * np.pi * mod / 1440.0),
        "dow_sin": np.sin(2 * np.pi * t.dayofweek / 7.0), "dow_cos": np.cos(2 * np.pi * t.dayofweek / 7.0)}, index=t)
    has = b["has_data"].fillna(0).values.astype(bool)
    allc.loc[~has, :] = np.nan
    A = allc[channels].to_numpy(np.float32)
    # a window is valid if all its bins have data: rolling count of valid bins == lookback
    ok = pd.Series(has.astype(np.int32)).rolling(lookback, min_periods=lookback).sum().values == lookback
    d = make_dataset(config, verbose=False)
    rows = d["X"].index
    p = b.index.get_indexer(rows)
    keep = ok[p]
    if verbose:
        print(f"[{config}] sequences: lookback {lookback} bins = {lookback * c['res'] / 60:g} h | channels {len(channels)} | "
              f"samples {keep.sum():,} of {len(rows):,} 2D rows (dropped: window touches a gap)")
    return {"A": A, "pos": p[keep], "index": rows[keep], "y": d["Y"]["active"][keep].to_numpy(np.float32),
            "lookback": lookback, "channels": list(channels), "cfg": c}


def windows(A, pos, lookback):
    """Materialise windows for the positions `pos` -> array (len(pos), lookback, channels). Use on small sets / batches."""
    offs = np.arange(-lookback + 1, 1)
    return A[np.asarray(pos)[:, None] + offs[None, :]]


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)


if __name__ == "__main__":
    print(f"elf_common v{VERSION} | configs {CONFIGS} | final test from {FINAL_TEST_START}")
    print("prepared bins found:", {r: table_exists(P.PREPARED_DIR / f'bins_{r}min') for r in (15, 60)})
