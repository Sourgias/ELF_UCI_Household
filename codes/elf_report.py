# -*- coding: utf-8 -*-
"""
elf_report.py  --  ONE script. Open in Spyder and press Run (F5).  No model training; takes a few minutes.

PART 1  DATA.  Rebuilds the dataset with exactly the preprocessing of the pipeline (bottom_up_final_v2.py / notebook):
        same cleaning, same 35 statistics per bin, same lags/rolling windows, same targets, same 80/20 split with purge.
        WEATHER is prepared as well and is always examined; it only enters the feature count when USE_WEATHER=1.
        It prints what we want to know about the data: how the target is defined, rows and features, dev/test periods, invented
        (forward-filled) minutes, gap-affected rows, components of the load (sub1, sub2, sub3, unmetered), how predictable each is
        with naive rules, and how much the weather can add beyond the time of day.
PART 2  RESULTS.  Reads the prediction CSVs you already have (two_stage_predictions_<TAG>_final.csv, else final_predictions_<TAG>_final.csv,
        and final_predictions_<TAG>_dev.csv) and prints, per configuration: full metric table (MAE, RMSE, R2, CVRMSE, NRMSE, bias),
        paired block-bootstrap CIs, dev-versus-test consistency, hourly error profile, bias by load level, and a
        "one hour ahead" comparison across resolutions (15 min x 4 steps, 30 min x 2 steps, 60 min x 1 step).

The module part can be imported by other scripts:  from elf_report import load_power, load_weather, build_dataset

Settings (environment variables or the lines below): POWER_DATA, WEATHER_DATA, PRED_DIR, USE_WEATHER=0/1, WEATHER_MODE=causal/interp,
CONFIGS="15:1,15:4,60:1"  (resolution in minutes : horizon in steps), REPORT_PART=1/2/both
Outputs: elf_report.txt (the whole report) and elf_report_results.csv (all metrics), next to the prediction CSVs.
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
# -------------------------------------------------------------------------------------------------------------------------
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    import holidays
except ImportError:                       # only the Is_Holiday column needs it
    holidays = None

# ------------------------------------------------------------------ settings
DATA_PATH = os.environ.get("POWER_DATA", str(P.POWER_FILE))
WEATHER_PATH = os.environ.get("WEATHER_DATA", str(P.WEATHER_FILE))
PRED_DIR = os.environ.get("PRED_DIR", str(P.RUNS_DIR))
REPORT_DIR = os.environ.get("ELF_REPORTS", str(P.REPORTS_DIR))   # where elf_report.txt / elf_report_results.csv are written
USE_WEATHER = os.environ.get("USE_WEATHER", "0") == "1"
WEATHER_MODE = os.environ.get("WEATHER_MODE", "causal")        # causal: hourly value held until the next one | interp: notebook (linear in time, looks up to 45 min ahead)
REPORT_PART = os.environ.get("REPORT_PART", "both").lower()
CONFIGS = [(15, 1), (15, 4), (30, 2), (60, 1)]
if os.environ.get("CONFIGS"):
    CONFIGS = [tuple(int(v) for v in c.split(":")) for c in os.environ["CONFIGS"].split(",")]
REMOVED_MONTHS = ["2006-12", "2008-08", "2010-11"]
W_COLS = ["temperature_2m", "apparent_temperature", "wind_speed_10m", "relative_humidity_2m", "rain"]
N_BOOT, SEED, CONTEXT_HOURS = 1000, 42, 24
KEY = ["Two-stage XGB + floor", "BU final", "BU baseline", "Direct XGB", "Direct XGB + extras", "Ridge", "Linear regression",
       "Naive: persistence", "Naive: same slot yesterday"]
PAIRS = [("BU final", "Direct XGB"), ("Two-stage XGB + floor", "BU final"), ("Two-stage XGB + floor", "Direct XGB"),
         ("BU final", "BU baseline")]

try:
    _SELF = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SELF = os.getcwd()
HERE = next((d for d in (PRED_DIR, _SELF, os.getcwd()) if os.path.isdir(d) and any(
    os.path.exists(os.path.join(d, f"{p}_predictions_{f}min_h{h}_final.csv")) for f, h in CONFIGS for p in ("two_stage", "final"))), _SELF)
try:
    os.makedirs(REPORT_DIR, exist_ok=True)
except OSError:
    REPORT_DIR = HERE
LINES = []
RESULT_ROWS = []


def out(s=""):
    print(s, flush=True)
    LINES.append(str(s))


def head(title, ch="="):
    out("\n" + ch * 100 + f"\n{title}\n" + ch * 100)


# ================================================================== MODULE PART (importable)
def load_power():
    """Cleaning of the pipeline. Returns (df 1-min cleaned, filled flags per minute, raw rows, share of minutes with subs > total)."""
    df = pd.read_csv(DATA_PATH, sep=";", na_values=["?", "NaN", ""], low_memory=False)
    df.index = pd.to_datetime(df.pop("Date") + " " + df.pop("Time"), format="%d/%m/%Y %H:%M:%S")
    df.index.name = "Datetime"
    df = df.apply(pd.to_numeric, errors="coerce")
    n_raw = len(df)
    df = df[~df.index.strftime("%Y-%m").isin(REMOVED_MONTHS)].copy()
    filled = df.isna().any(axis=1).astype(np.int8)                    # 1 = minute missing in the raw file, later forward-filled
    if "Global_intensity" in df.columns:
        df = df.drop(columns=["Global_intensity"])
    df = df.ffill().bfill()
    unmet_raw = (df["Global_active_power"] * (1000.0 / 60.0)) - df["Sub_metering_1"] - df["Sub_metering_2"] - df["Sub_metering_3"]
    df["Unmetered_Load"] = unmet_raw.clip(lower=0)
    return df, filled, n_raw, float((unmet_raw < 0).mean())


def load_weather(freq_min, mode=WEATHER_MODE, path=WEATHER_PATH):
    """Hourly weather -> bins of freq_min. mode 'causal' holds each hourly value until the next one (no look-ahead);
    mode 'interp' is the notebook version (linear in time, so a bin already 'knows' part of the next hour). Returns (frame, hourly local frame)."""
    dfw = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    if dfw.index.tz is not None:
        dfw.index = dfw.index.tz_convert("Europe/Paris").tz_localize(None)
    else:
        dfw.index = dfw.index.tz_localize("UTC").tz_convert("Europe/Paris").tz_localize(None)
    dfw = dfw[~dfw.index.duplicated(keep="first")][W_COLS]
    hourly = dfw.copy()
    rule = f"{freq_min}min"
    if mode == "interp":
        w = dfw.resample(rule).asfreq()
        cont = ["temperature_2m", "apparent_temperature", "wind_speed_10m", "relative_humidity_2m"]
        w[cont] = w[cont].interpolate(method="time")
        w["rain"] = w["rain"].ffill().fillna(0)
        w = w.bfill().ffill()
    else:
        w = dfw.resample(rule).ffill().bfill() if freq_min < 60 else dfw.resample(rule).asfreq().ffill().bfill()
    return w, hourly


def build_dataset(df_raw, freq_min, horizon):
    """Features and targets exactly as in bottom_up_final_v2.py. Returns a dict (final table, extras, naive references, column groups)."""
    HOURS, SPD, GAP = freq_min / 60.0, 1440 // freq_min, horizon - 1
    assert 1440 % freq_min == 0 and freq_min % 15 == 0 and SPD - horizon > 0
    h2s = lambda h: int(round(h * 60 / freq_min))
    LAGS = sorted({h2s(h) for h in [0.25, 0.5, 1, 2, 4, 24, 48] if h * 60 >= freq_min})
    ROLLS = sorted({max(h2s(h), 2) for h in [1, 2, 4, 24]})
    stats = ["mean", "last", "min", "max", "std"]
    base_vars = ["Global_active_power", "Global_reactive_power", "Unmetered_Load", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Voltage"]
    rule = f"{freq_min}min"
    d = df_raw.resample(rule).agg({c: stats for c in base_vars})
    d.columns = [f"{c[0]}_{c[1]}" for c in d.columns]
    d = d.dropna()
    n_bins = len(d)
    stat_cols = list(d.columns)
    mod = d.index.hour * 60 + d.index.minute
    dow, doy = d.index.dayofweek, d.index.dayofyear
    d["Time_sin"], d["Time_cos"] = np.sin(2 * np.pi * mod / 1440.0), np.cos(2 * np.pi * mod / 1440.0)
    d["DayOfWeek_sin"], d["DayOfWeek_cos"] = np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0)
    d["DayOfYear_sin"], d["DayOfYear_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    fr_h = holidays.France() if holidays is not None else set()
    d["Is_Holiday"] = d.index.map(lambda t: int(t.date() in fr_h))
    d["Is_Weekend"] = (d.index.dayofweek >= 5).astype(int)
    time_cols = ["Time_sin", "Time_cos", "DayOfWeek_sin", "DayOfWeek_cos", "DayOfYear_sin", "DayOfYear_cos", "Is_Holiday", "Is_Weekend"]
    d["Active_energy_kWh"] = d["Global_active_power_mean"] * HOURS
    for i in (1, 2, 3):
        d[f"Sub{i}_energy_kWh"] = df_raw[f"Sub_metering_{i}"].resample(rule).sum() / 1000.0
    d["SubSum_energy_kWh"] = d["Sub1_energy_kWh"] + d["Sub2_energy_kWh"] + d["Sub3_energy_kWh"]
    d["Reactive_energy_kVArh"] = d["Global_reactive_power_mean"] * HOURS
    energy_cols = ["Active_energy_kWh", "Sub1_energy_kWh", "Sub2_energy_kWh", "Sub3_energy_kWh", "SubSum_energy_kWh", "Reactive_energy_kVArh"]
    cols_to_lag = [f"{v}_{s}" for v in base_vars for s in ("last", "mean") if v in ("Global_active_power", "Global_reactive_power", "Unmetered_Load",
                   "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Voltage")]
    # same 14 columns and the same order as the pipeline
    cols_to_lag = ["Global_active_power_last", "Global_active_power_mean", "Global_reactive_power_last", "Global_reactive_power_mean",
                   "Unmetered_Load_last", "Unmetered_Load_mean", "Sub_metering_1_last", "Sub_metering_1_mean",
                   "Sub_metering_2_last", "Sub_metering_2_mean", "Sub_metering_3_last", "Sub_metering_3_mean", "Voltage_last", "Voltage_mean"]
    nf = {}
    for col in cols_to_lag:
        for lag in LAGS:
            nf[f"{col}_lag_{lag}"] = d[col].shift(lag)
        for win in ROLLS:
            nf[f"{col}_roll_mean_{win}"] = d[col].shift(1).rolling(window=win, min_periods=win).mean()
            nf[f"{col}_roll_std_{win}"] = d[col].shift(1).rolling(window=win, min_periods=win).std()
    hist = pd.DataFrame(nf, index=d.index)
    d = pd.concat([d, hist], axis=1)
    ex = {}
    for nm, col in [("um", "Unmetered_Load_mean"), ("ga", "Global_active_power_mean"), ("s1", "Sub_metering_1_mean"),
                    ("s2", "Sub_metering_2_mean"), ("s3", "Sub_metering_3_mean")]:
        for k in (1, 2, 7):
            ex[f"ex_{nm}_lag_{k}d"] = d[col].shift(k * SPD - horizon)
    um = d["Unmetered_Load_mean"]
    ex["ex_um_roll_mean_2d"] = um.shift(1).rolling(2 * SPD, min_periods=2 * SPD).mean()
    ex["ex_um_roll_mean_7d"] = um.shift(1).rolling(7 * SPD, min_periods=7 * SPD).mean()
    ex["ex_um_roll_q10_1d"] = um.shift(1).rolling(SPD, min_periods=SPD).quantile(0.1)
    ex["ex_um_roll_max_1d"] = um.shift(1).rolling(SPD, min_periods=SPD).max()
    extras = pd.DataFrame(ex, index=d.index)
    ga = d["Global_active_power_mean"]
    naive = pd.DataFrame({"Naive: persistence": ga, "Naive: same slot yesterday": ga.shift(SPD - horizon)}, index=d.index)
    d["target_active"] = d["Global_active_power_mean"].shift(-horizon)
    for i in (1, 2, 3):
        d[f"target_sub{i}"] = d[f"Sub{i}_energy_kWh"].shift(-horizon)
    final = d.dropna()
    subs_kw = (final["target_sub1"] + final["target_sub2"] + final["target_sub3"]) / HOURS
    resid = final["target_active"] - subs_kw
    neg_target = float((resid < 0).mean())
    final["target_unmet"] = resid.clip(lower=0)
    target_cols = ["target_active", "target_sub1", "target_sub2", "target_sub3", "target_unmet"]
    feature_cols = [c for c in final.columns if c not in target_cols]
    split_idx = int(len(final) * 0.80)
    n_tr = split_idx - GAP
    return dict(final=final, extras=extras.loc[final.index], naive=naive.loc[final.index], feature_cols=feature_cols, target_cols=target_cols,
                groups=dict(stats=stat_cols, time=time_cols, energy=energy_cols, lag_roll=list(hist.columns), extras=list(extras.columns)),
                HOURS=HOURS, SPD=SPD, GAP=GAP, LAGS=LAGS, ROLLS=ROLLS, n_bins=n_bins, neg_target=neg_target, split_idx=split_idx, n_tr=n_tr,
                freq=freq_min, horizon=horizon)


# ================================================================== helpers
def rmse(y, p): return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))
def mae(y, p): return float(np.mean(np.abs(np.asarray(p) - np.asarray(y))))
def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def metric_row(y, p):
    rm = rmse(y, p)
    return {"MAE": mae(y, p), "RMSE": rm, "R2": r2(y, p), "CVRMSE %": rm / np.mean(y) * 100,
            "NRMSE % (range)": rm / (np.max(y) - np.min(y)) * 100, "bias": float(np.mean(np.asarray(p) - np.asarray(y)))}


def fmt(df, nd=4):
    return df.to_string(float_format=lambda v: f"{v:.{nd}f}")


def pair_bootstrap(P, y, keep, days, rng, pairs=PAIRS):
    idx = np.flatnonzero(keep)
    ud, inv = np.unique(days[idx], return_inverse=True)
    D = len(ud)
    cols = list(P.columns)
    err2 = np.zeros((D, len(cols)))
    for j, c in enumerate(cols):
        err2[:, j] = np.bincount(inv, weights=(P[c].values[idx] - y[idx]) ** 2, minlength=D)
    cnt = np.bincount(inv, minlength=D).astype(float)
    draws = rng.integers(0, D, (N_BOOT, D))
    R = np.sqrt(err2[draws].sum(axis=1) / cnt[draws].sum(axis=1)[:, None])
    res = {}
    for a, b in pairs:
        if a in cols and b in cols:
            ratio = (R[:, cols.index(a)] / R[:, cols.index(b)] - 1) * 100
            lo, hi = np.percentile(ratio, [2.5, 97.5])
            res[(a, b)] = ((rmse(y[idx], P[a].values[idx]) / rmse(y[idx], P[b].values[idx]) - 1) * 100, lo, hi, D)
    return res


# ================================================================== PART 1: DATA
def part1(df, filled, cfg_list):
    head("PART 1 - DATA: what the preprocessing produces")
    out(f"Weather: file {'found' if os.path.exists(WEATHER_PATH) else 'NOT found'} ({WEATHER_PATH}) | mode = {WEATHER_MODE} | included in the feature count: {USE_WEATHER}")
    cache = {}
    for freq, hor in cfg_list:
        tag = f"{freq}min_h{hor}"
        ds = build_dataset(df, freq, hor)
        cache[tag] = ds
        f, HOURS = ds["final"], ds["HOURS"]
        n, split_idx, n_tr, GAP = len(f), ds["split_idx"], ds["n_tr"], ds["GAP"]
        dev, test = f.iloc[:n_tr], f.iloc[split_idx:]
        head(f"{tag}: resolution {freq} min, horizon {hor} step(s)", "#")
        out("TARGET DEFINITION (Veit et al. 2014 convention: resolution = interval, value = mean power of the interval)")
        out(f"  a row stamped t has features up to the end of the bin [t, t+{freq}min); the target is the mean power of the bin that starts at t + {hor * freq} min,\n"
            f"  i.e. covering [{(hor) * freq}, {(hor + 1) * freq}) minutes after t. Lead time from the end of the information to the start of the target: {(hor - 1) * freq} min;\n"
            f"  to the end of the target: {hor * freq} min. Sub-meter targets are ENERGY (kWh per bin); kW = kWh / {HOURS}.")
        g = ds["groups"]
        nfeat = len(ds["feature_cols"])
        out(f"\nROWS AND FEATURES\n  1-min rows after cleaning: {len(df):,} | bins with data: {ds['n_bins']:,} | final rows: {n:,} (lost to lags and targets: {ds['n_bins'] - n:,})")
        out(f"  lags (steps): {ds['LAGS']} | rolling windows (steps): {ds['ROLLS']}")
        out(f"  feature groups: statistics {len(g['stats'])} + time/calendar {len(g['time'])} + energy {len(g['energy'])} + lags/rolling {len(g['lag_roll'])} = {nfeat} base features"
            f" | extras (separate, used only by the '+extras' models): {len(g['extras'])} | weather: {len(W_COLS)}")
        out(f"  total with weather: {nfeat + len(W_COLS)} | feature count used in this run (USE_WEATHER={int(USE_WEATHER)}): {nfeat + (len(W_COLS) if USE_WEATHER else 0)}")
        out(f"  NaN left in features: {int(f[ds['feature_cols']].isna().sum().sum())} (must be 0) | rows where predicted subs would exceed the total (target level): {ds['neg_target'] * 100:.2f}%")

        out(f"\nSPLIT (80/20 chronological, purge of {GAP} row(s) before the boundary)")
        out(f"  development: {len(dev):,} rows  {dev.index[0]}  to  {dev.index[-1]}")
        out(f"  final test : {len(test):,} rows  {test.index[0]}  to  {test.index[-1]}   ({(test.index[-1] - test.index[0]).days} days)")

        # invented minutes and gap-affected rows
        step = pd.Timedelta(minutes=freq)
        fb = filled.resample(f"{freq}min").max()
        grid = pd.date_range(fb.index.min(), fb.index.max(), freq=f"{freq}min")
        fb = fb.reindex(grid).fillna(0)
        ctx = fb.rolling(int(CONTEXT_HOURS * 60 / freq) + 1, min_periods=1).max()
        tgt_t = f.index + pd.Timedelta(minutes=freq * hor)
        tgt_f = fb.reindex(tgt_t).fillna(0).values.astype(bool)
        ctx_f = ctx.reindex(f.index).fillna(0).values.astype(bool)
        pos = np.arange(n)
        isdev, istest = pos < n_tr, pos >= split_idx
        gap_pos = np.flatnonzero((f.index.to_series().diff() > step).values)
        gap_aff = np.zeros(n, bool)
        for p in gap_pos:
            gap_aff[p:min(n, p + max(ds["LAGS"] + ds["ROLLS"]))] = True
            gap_aff[max(p - 1, 0)] = True
        out("\nROW QUALITY")
        out(f"  target bin contains invented (forward-filled) minutes: dev {int((tgt_f & isdev).sum()):,} ({(tgt_f & isdev).sum() / isdev.sum() * 100:.2f}%) | "
            f"test {int((tgt_f & istest).sum()):,} ({(tgt_f & istest).sum() / istest.sum() * 100:.2f}%)")
        out(f"  same, or invented minutes in the previous {CONTEXT_HOURS} h of input: dev {int(((tgt_f | ctx_f) & isdev).sum()):,} | test {int(((tgt_f | ctx_f) & istest).sum()):,}")
        out(f"  rows whose lags/rolling cross a time hole (removed months): {int(gap_aff.sum()):,} (dev {int((gap_aff & isdev).sum()):,}, test {int((gap_aff & istest).sum()):,}); holes: "
            + (", ".join(f"{fmt_td(f.index[p] - f.index[p - 1])} before {f.index[p]}" for p in gap_pos) if len(gap_pos) else "none"))

        # components of the load
        comp = pd.DataFrame({"total kW": f["target_active"], "sub1 kW": f["target_sub1"] / HOURS, "sub2 kW": f["target_sub2"] / HOURS,
                             "sub3 kW": f["target_sub3"] / HOURS, "unmetered kW": f["target_unmet"]})
        out("\nLOAD COMPONENTS (targets, kW; share = mean of the component / mean of the total)")
        rows = []
        for nm, sl in (("dev", isdev), ("test", istest)):
            for c in comp.columns:
                x = comp.loc[sl, c]
                rows.append({"set": nm, "component": c, "mean": x.mean(), "std": x.std(), "share %": x.mean() / comp.loc[sl, "total kW"].mean() * 100,
                             "zero %": (x <= 1e-9).mean() * 100, "p95": x.quantile(0.95)})
        out(fmt(pd.DataFrame(rows).set_index(["set", "component"]), 3))
        out("  correlation of the components (dev):")
        out(fmt(comp[isdev].corr(), 2))

        # naive predictability (no training)
        out("\nNAIVE BASELINES (no training) - how predictable each part is with 'same as now' and 'same slot yesterday'")
        cur = {"total": (f["Global_active_power_mean"], f["target_active"]), "sub1 (kWh)": (f["Sub1_energy_kWh"], f["target_sub1"]),
               "sub2 (kWh)": (f["Sub2_energy_kWh"], f["target_sub2"]), "sub3 (kWh)": (f["Sub3_energy_kWh"], f["target_sub3"]),
               "unmetered kW": ((f["Global_active_power_mean"] - f["SubSum_energy_kWh"] / HOURS).clip(lower=0), f["target_unmet"])}
        rows = []
        for nm, (x, y) in cur.items():
            for sn, sl in (("dev", isdev), ("test", istest)):
                m = metric_row(y[sl].values, x[sl].values)
                rows.append({"part": nm, "set": sn, "persistence R2": m["R2"], "persistence RMSE": m["RMSE"]})
        out(fmt(pd.DataFrame(rows).set_index(["part", "set"]), 3))
        rows = []
        for nm in ("Naive: persistence", "Naive: same slot yesterday"):
            for sn, sl in (("dev", isdev), ("test", istest)):
                x = ds["naive"][nm].values
                rows.append({"model": nm, "set": sn, **metric_row(f["target_active"].values[sl], x[sl])})
        out(fmt(pd.DataFrame(rows).set_index(["model", "set"])))

        # alignment with existing predictions
        for pre in ("two_stage", "final"):
            pf = os.path.join(HERE, f"{pre}_predictions_{tag}_final.csv")
            if os.path.exists(pf):
                pi = pd.read_csv(pf, index_col=0, parse_dates=True).index
                same = len(pi) == len(test) and bool((pi == test.index).all())
                out(f"\nCHECK: the test rows of this dataset are identical to the rows scored in {os.path.basename(pf)}: {'YES' if same else 'NO (' + str(len(pi.intersection(test.index))) + ' in common)'}")
                break

    # weather
    head("WEATHER: can it add anything beyond the time of day?")
    if not os.path.exists(WEATHER_PATH):
        out("Weather file not found: skipped.")
        return cache
    for freq, hor in cfg_list[:1] + [c for c in cfg_list if c[0] == 60][:1]:
        tag = f"{freq}min_h{hor}"
        ds = cache[tag]
        f, HOURS = ds["final"], ds["HOURS"]
        w, hourly = load_weather(freq)
        wj = w.reindex(f.index)
        n_tr = ds["n_tr"]
        out(f"\n[{tag}] weather mode '{WEATHER_MODE}': {len(hourly):,} hourly rows {hourly.index.min()} to {hourly.index.max()}; "
            f"dataset rows without weather: {int(wj.isna().any(axis=1).sum()):,}")
        loc = hourly["temperature_2m"].groupby(hourly.index.hour).mean()
        out(f"  sanity of the UTC -> Europe/Paris conversion: mean temperature peaks at local hour {int(loc.idxmax())}:00 (expected about 14-16) and is lowest at {int(loc.idxmin())}:00 (expected about 5-7)")
        comp = pd.DataFrame({"total": f["target_active"], "sub1": f["target_sub1"] / HOURS, "sub2": f["target_sub2"] / HOURS,
                             "sub3": f["target_sub3"] / HOURS, "unmetered": f["target_unmet"]})
        dv = f.index[:n_tr]
        hr = f.index.hour
        rows = []
        ok = ~wj.iloc[:n_tr].isna().any(axis=1).values
        out(f"  development rows with weather available: {int(ok.sum()):,} of {n_tr:,} (correlations use only these)")
        for wc in W_COLS:
            x = wj[wc].iloc[:n_tr][ok]
            dvo = dv[ok]
            row = {"weather variable": wc}
            for c in comp.columns:
                y = comp[c].iloc[:n_tr][ok]
                row[f"corr {c}"] = float(np.corrcoef(x.values, y.values)[0, 1]) if ok.sum() > 10 else np.nan
                xr = x - x.groupby(dvo.hour).transform("mean")
                yr = y - y.groupby(dvo.hour).transform("mean")
                row[f"deseason {c}"] = float(np.corrcoef(xr.values, yr.values)[0, 1]) if ok.sum() > 10 else np.nan
            rows.append(row)
        out("  Pearson correlation with the target on the DEVELOPMENT rows only; 'deseason' removes the mean by hour of day from both sides:")
        out(fmt(pd.DataFrame(rows).set_index("weather variable"), 3))
        out("  Reading: if the deseasonalised correlations are all near 0 (below about 0.05), the weather carries almost nothing that the time of day does not already give.")
    out("\nTo test weather inside the bottom-up models run the pipeline with these weather columns added as features (dev first, then final);\n"
        "this script only prepares and examines them. Use WEATHER_MODE=causal for a fair test (interp lets a bin see up to 45 min of the next hour).")
    return cache


def fmt_td(td):
    mins = td.total_seconds() / 60
    return f"{mins:.0f} min" if mins < 180 else (f"{mins / 60:.1f} h" if mins < 2880 else f"{mins / 1440:.1f} days")


# ================================================================== PART 2: RESULTS
def read_preds(tag, mode):
    names = ([f"two_stage_predictions_{tag}_final.csv", f"final_predictions_{tag}_final.csv"] if mode == "final" else [f"final_predictions_{tag}_dev.csv"])
    for nme in names:
        p = os.path.join(HERE, nme)
        if os.path.exists(p):
            P = pd.read_csv(p, index_col=0, parse_dates=True)
            y = P.pop("actual").values
            return P, y, nme
    return None, None, None


def part2(cfg_list):
    head("PART 2 - RESULTS: what the predictions say")
    out(f"Prediction folder: {HERE}")
    one_hour = []
    for freq, hor in cfg_list:
        tag = f"{freq}min_h{hor}"
        P, y, fn = read_preds(tag, "final")
        head(f"{tag}: resolution {freq} min, horizon {hor} step(s) (target ends {freq * hor} min after the last known bin ends)", "#")
        if P is None:
            out("No prediction file found: skipped.")
            continue
        out(f"Test predictions: {fn} | rows {len(y):,}")
        t = P.index
        models = [m for m in KEY if m in P.columns]
        tbl = pd.DataFrame({m: metric_row(y, P[m].values) for m in models}).T.sort_values("RMSE")
        if "Direct XGB" in tbl.index:
            tbl["RMSE vs Direct %"] = (tbl["RMSE"] / tbl.loc["Direct XGB", "RMSE"] - 1) * 100
        if "BU final" in tbl.index:
            tbl["RMSE vs BU final %"] = (tbl["RMSE"] / tbl.loc["BU final", "RMSE"] - 1) * 100
        out("\nFINAL TEST - metrics (kW). CVRMSE = RMSE / mean load; NRMSE = RMSE / (max - min); bias = mean(prediction - actual); negative % = better:")
        out(fmt(tbl))
        for m in tbl.index:
            RESULT_ROWS.append({"config": tag, "set": "test", "model": m, **tbl.loc[m].to_dict()})

        rng = np.random.default_rng(SEED)
        tgt_t = t + pd.Timedelta(minutes=freq * hor)
        days = pd.factorize(tgt_t.normalize())[0]
        res = pair_bootstrap(P, y, np.ones(len(y), bool), days, rng)
        out(f"\nPAIRED BLOCK BOOTSTRAP ({N_BOOT} resamples of whole days, {next(iter(res.values()))[3] if res else 0} days): RMSE change a vs b, 95% CI")
        for (a, b), (pt, lo, hi, D) in res.items():
            out(f"   {a} vs {b}: {pt:+.2f}%   CI [{lo:+.2f}%, {hi:+.2f}%]   excludes 0: {'yes' if (lo > 0 or hi < 0) else 'no'}")
        out("   (CI covers only which days happened to be in the test; not seeds, not other households or periods; no correction for the number of comparisons.)")

        Pd, yd, fnd = read_preds(tag, "dev")
        if Pd is not None:
            rows = []
            for m in models:
                if m in Pd.columns:
                    rd, rt = rmse(yd, Pd[m].values), rmse(y, P[m].values)
                    rows.append({"model": m, "RMSE dev (OOF)": rd, "RMSE test": rt, "test vs dev %": (rt / rd - 1) * 100})
            dtab = pd.DataFrame(rows).set_index("model")
            out(f"\nDEV (out-of-fold, {fnd}) versus TEST. A model whose ranking or gap changes a lot between the two is a warning sign:")
            out(fmt(dtab))
            if all(k in dtab.index for k in ("BU final", "Direct XGB")):
                gd = (dtab.loc["BU final", "RMSE dev (OOF)"] / dtab.loc["Direct XGB", "RMSE dev (OOF)"] - 1) * 100
                gt = (dtab.loc["BU final", "RMSE test"] / dtab.loc["Direct XGB", "RMSE test"] - 1) * 100
                out(f"   BU final vs Direct: dev {gd:+.2f}%  |  test {gt:+.2f}%")

        # hourly profile
        hr = tgt_t.hour
        cols = [m for m in ("BU final", "Direct XGB", "Two-stage XGB + floor", "Naive: persistence") if m in P.columns]
        prof = pd.DataFrame({m: [rmse(y[hr == h], P[m].values[hr == h]) for h in range(24)] for m in cols}, index=range(24))
        prof.index.name = "hour of target"
        if "BU final" in prof and "Direct XGB" in prof:
            prof["BU vs Direct %"] = (prof["BU final"] / prof["Direct XGB"] - 1) * 100
        out("\nHOURLY ERROR PROFILE (RMSE kW by hour of the target bin; negative % = bottom-up better):")
        out(fmt(prof, 3))
        if "BU vs Direct %" in prof:
            night, day = list(range(0, 7)) + [23], list(range(7, 23))
            out(f"   mean gain of BU over Direct: night (23-06) {prof.loc[night, 'BU vs Direct %'].mean():+.2f}% | day (07-22) {prof.loc[day, 'BU vs Direct %'].mean():+.2f}%")

        # bias by load level
        bins = [0, 0.5, 1, 2, 3, 4, np.inf]
        lab = ["0-0.5", "0.5-1", "1-2", "2-3", "3-4", "4+"]
        band = pd.cut(y, bins=bins, labels=lab, include_lowest=True)
        bcols = [m for m in ("BU final", "Direct XGB", "Two-stage XGB + floor") if m in P.columns]
        brow = []
        for lv in lab:
            sel = np.asarray(band == lv)
            if sel.any():
                brow.append({"actual load (kW)": lv, "rows": int(sel.sum()), **{f"bias {m}": float(np.mean(P[m].values[sel] - y[sel])) for m in bcols}})
        out("\nBIAS BY LOAD LEVEL (mean of prediction - actual, kW; negative = under-prediction of peaks):")
        out(fmt(pd.DataFrame(brow).set_index("actual load (kW)"), 3))
        if freq * hor == 60 and "BU final" in P.columns and "Direct XGB" in P.columns:
            one_hour.append((tag, freq, hor, P, y))

    if one_hour:
        head("ONE HOUR AHEAD, THREE WAYS (same question as in Koukaras, Mustapha, Mystakidis, Tjortjis, Energies 2024)")
        out("1 hour ahead can be reached with 4 steps of 15 min, 2 steps of 30 min or 1 step of 60 min. The targets are NOT the same quantity:\n"
            "a 60-min step predicts the mean of the whole next hour, a 15-min step predicts one quarter-hour that ends one hour ahead.\n"
            "Absolute RMSE/MAE therefore differ partly because the target differs; CVRMSE and R2 make the scales comparable, not the targets.")
        rows = []
        for tag, freq, hor, P, y in one_hour:
            for m in ("BU final", "Direct XGB", "Naive: persistence"):
                if m in P.columns:
                    rows.append({"setting": f"{freq} min x {hor} step(s)", "model": m, **metric_row(y, P[m].values)})
        out(fmt(pd.DataFrame(rows).set_index(["setting", "model"])[["MAE", "RMSE", "R2", "CVRMSE %", "NRMSE % (range)"]]))
        gains = {f"{freq} min x {hor}": (rmse(y, P["BU final"].values) / rmse(y, P["Direct XGB"].values) - 1) * 100 for tag, freq, hor, P, y in one_hour}
        out("   BU final vs Direct XGB (RMSE %): " + " | ".join(f"{k}: {v:+.2f}%" for k, v in gains.items()))
    return


# ================================================================== main
if __name__ == "__main__":
    out(f"elf_report.py | configurations {CONFIGS} | part {REPORT_PART} | USE_WEATHER={int(USE_WEATHER)} | WEATHER_MODE={WEATHER_MODE}")
    if REPORT_PART in ("1", "both"):
        out(f"Loading {DATA_PATH}")
        df, filled, n_raw, neg_share = load_power()
        head("RAW DATA")
        out(f"rows read: {n_raw:,} | after removing {REMOVED_MONTHS}: {len(df):,} ({df.index.min()} to {df.index.max()})")
        out(f"minutes missing in the raw file (forward-filled): {int(filled.sum()):,} ({filled.mean() * 100:.2f}%) | minutes where the sub-meters exceed the total: {neg_share * 100:.3f}% (expected about 0.01%)")
        nan_run = filled.astype(bool)
        grp = (nan_run != nan_run.shift()).cumsum()
        runs = nan_run.groupby(grp).agg(["first", "size"])
        runs = runs[runs["first"]]
        if len(runs):
            L = runs["size"]
            out(f"filled stretches: {len(runs)} | longest {int(L.max()):,} min ({L.max() / 1440:.1f} days) | >= 1 hour: {int((L >= 60).sum())} stretches = {L[L >= 60].sum() / L.sum() * 100:.0f}% of all filled minutes")
        part1(df, filled, CONFIGS)
    if REPORT_PART in ("2", "both"):
        part2(CONFIGS)
    if RESULT_ROWS:
        pd.DataFrame(RESULT_ROWS).to_csv(os.path.join(REPORT_DIR, "elf_report_results.csv"), index=False)
    with open(os.path.join(REPORT_DIR, "elf_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES))
    print(f"\nSaved: elf_report.txt and elf_report_results.csv in {REPORT_DIR}")
