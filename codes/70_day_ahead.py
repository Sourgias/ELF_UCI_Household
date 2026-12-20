r"""
70_day_ahead.py  -  day-ahead: at midnight, forecast the 24 hourly loads of the coming day
============================================================================================
Save as:  ELF_UCI_Household\codes\70_day_ahead.py      Run: Spyder F5 or PowerShell (python -u).  About 10-20 min.
Needs:    01 (elf_common >= 1.4).

WHY  The open item of the project (Mystakidis et al. 2025 forecast a day ahead; Veit et al. 2014 go up to 24 h).
     At 15 min - 1 h the last value dominated; a day ahead it does not, so weather and similar days get a real chance.

SET-UP
  Origin: 00:00 of day D (everything up to the end of D-1 is known). Targets: the mean load of the 24 hours of D.
  One table of (day, hour) rows: the 60x1 features at the origin (load history up to midnight) + the calendar of the
  TARGET hour and day + hour-specific history: the same hour yesterday, one week ago and the mean of the last 4 same
  weekdays. One LightGBM for all 24 hours (the hour is an input): a "direct, one model" strategy.
  Folds: the same protocol as every script (4 forward folds on development days, test = Feb-Oct 2010, never used to choose).

CANDIDATES
  yesterday         the same hour yesterday
  last_week         the same hour one week ago
  mean_4_weekdays   the mean of the same hour on the last 4 same weekdays
  similar_days      the 10 past days whose previous day looked most like yesterday (24-hour shape + day type of D):
                    the mean of what came after them (no training; archive = development days before the month)
  lgbm              LightGBM (05 settings), no weather
  lgbm_wx_oracle    + the MEASURED weather of the target hour. An upper bound: a real forecast of the weather is
                    worse than the measurement, so this shows the most that weather can give.
RULE, WRITTEN BEFORE RUNNING
  The model chosen is the best on dev_oof. A difference is real if the day-block bootstrap 95% CI excludes 0.
  Expectation: lgbm beats the rules by a clear margin; weather helps more than at 15 min (maybe 1-3%), similar days
  close to the rules.

Outputs (results\70_day_ahead\): scores.csv, by_hour.csv, predictions_<split>.csv, report.txt, 01_rmse_by_hour.png
    (+ leaderboard rows, config "day_ahead_60")
"""
import io
import os
import sys
import time
import warnings

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
sys.path.insert(0, _HERE)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import elf_common as C

# ------------------------------------------------------------------------------------------------ SETTINGS
N_SIMILAR = 10
MIN_ARCHIVE_DAYS = 180
N_BOOT = 1000
OVERWRITE = False
SHOW_PLOTS = False
DPI = 150
CFG_NAME = "day_ahead_60"
# -----------------------------------------------------------------------------------------------------------
warnings.filterwarnings("ignore", category=RuntimeWarning)
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed"
OUT = C.out_dir(__file__)
log = io.StringIO()


def say(*a):
    print(*a, flush=True)
    print(*a, file=log)


if (OUT / "scores.csv").exists() and not OVERWRITE:
    print(f"{OUT / 'scores.csv'} exists. Set OVERWRITE = True to run again.")
    sys.exit()

C.banner(f"70_day_ahead  |  hourly, origin 00:00, 24 targets  |  model {C.gbm_name()}  |  elf_common v{C.VERSION}")
t0 = time.time()
b = C.load_table(C.bins_stem(60))
P = b["Global_active_power_mean"]                       # hourly load on the complete grid (NaN in gaps)
d = C.make_dataset("60x1", weather=True, verbose=False)
X60 = d["X"]
wx_cols = [c for c in X60.columns if c.startswith("wx_")]
base_cols = [c for c in X60.columns if c not in wx_cols]

# ---- the (day, hour) table
days = pd.date_range(P.index.min().normalize() + pd.Timedelta(days=8), P.index.max().normalize(), freq="D")
rows = []
for D in days:
    o = D - pd.Timedelta(hours=1)                       # row stamped 23:00 of D-1 = information up to 00:00 of D
    if o not in X60.index:
        continue
    for h in range(24):
        tt = D + pd.Timedelta(hours=h)
        rows.append((D, h, tt, o))
T = pd.DataFrame(rows, columns=["day", "hour", "target_time", "origin"])
T["y"] = P.reindex(T.target_time).values
T["yesterday"] = P.reindex(T.target_time - pd.Timedelta(days=1)).values
T["last_week"] = P.reindex(T.target_time - pd.Timedelta(days=7)).values
T["mean_4_weekdays"] = np.nanmean(np.column_stack([P.reindex(T.target_time - pd.Timedelta(days=7 * k)).values for k in (1, 2, 3, 4)]), axis=1)
T = T.dropna(subset=["y", "yesterday", "last_week", "mean_4_weekdays"])
full = T.groupby("day").size()
T = T[T.day.isin(full[full == 24].index)].reset_index(drop=True)      # complete days only
tt = pd.DatetimeIndex(T.target_time)
try:
    import holidays
    fr = holidays.France(years=range(tt.year.min(), tt.year.max() + 1))
    hol = np.isin(tt.date, list(fr.keys())).astype(int)
except ImportError:
    hol = np.zeros(len(T), int)
CAL = pd.DataFrame({"h": T.hour, "h_sin": np.sin(2 * np.pi * T.hour / 24), "h_cos": np.cos(2 * np.pi * T.hour / 24),
                    "dow": tt.dayofweek, "doy_sin": np.sin(2 * np.pi * tt.dayofyear / 365.25),
                    "doy_cos": np.cos(2 * np.pi * tt.dayofyear / 365.25), "weekend": (tt.dayofweek >= 5).astype(int),
                    "holiday": hol, "yesterday": T.yesterday, "last_week": T.last_week, "mean_4_weekdays": T.mean_4_weekdays})
ORIG = X60.loc[T.origin, base_cols].reset_index(drop=True).add_prefix("o_")
WX = X60[wx_cols].reindex(pd.DatetimeIndex(T.target_time)).reset_index(drop=True)
XA = pd.concat([ORIG, CAL], axis=1)
XA.index = pd.DatetimeIndex(T.target_time)
XW = pd.concat([XA.reset_index(drop=True), WX], axis=1)
XW.index = XA.index
ok = XW.notna().all(axis=1).values
T, XA, XW = T[ok].reset_index(drop=True), XA[ok], XW[ok]
y = pd.Series(T.y.values, index=XA.index)
say(f"rows (day x hour) {len(T):,} | days {T.day.nunique():,} | features {XA.shape[1]} (+ {len(wx_cols)} weather) | {time.time() - t0:.0f} s")

# ---- splits by DAY (so a day is never cut between train and prediction)
day_of = pd.Series(T.day.values, index=XA.index)
dev = (day_of < C.FINAL_TEST_START).values
fin = ~dev
dev_days = np.array(sorted(day_of[dev].unique()))
from sklearn.model_selection import TimeSeriesSplit
folds = []
for tr_d, te_d in TimeSeriesSplit(n_splits=4).split(dev_days):
    tr = np.where(dev & day_of.isin(dev_days[tr_d]).values)[0]
    te = np.where(dev & day_of.isin(dev_days[te_d]).values)[0]
    folds.append((tr, te))
SPLITS = [("dev_oof", tr, te) for tr, te in folds] + [("final", np.where(dev)[0], np.where(fin)[0])]

# ---- models with training
fp = C.model_fp("gbm")
PRED = {"dev_oof": {}, "final": {}}
for name, Xm in (("lgbm", XA), ("lgbm_wx_oracle", XW)):
    for split, tr, te in SPLITS:
        p = pd.Series(fp(Xm.iloc[tr], y.iloc[tr], Xm.iloc[te]), index=Xm.index[te])
        PRED[split].setdefault(name, []).append(p)
    print(f"   {name} done ({time.time() - t0:.0f} s)", flush=True)

# ---- similar days: yesterday's 24-hour shape + day type of D; archive = days before the month (dev only for the test)
prof = P.groupby(P.index.normalize()).apply(lambda s: s.values if len(s) == 24 and np.isfinite(s.values).all() else None).dropna()
prof = pd.DataFrame(np.vstack(prof.values), index=prof.index)          # day -> its 24 hourly values
pairs = [(D, D - pd.Timedelta(days=1)) for D in prof.index if D - pd.Timedelta(days=1) in prof.index]
Dd = pd.DatetimeIndex([p[0] for p in pairs])
feat = prof.loc[[p[1] for p in pairs]].values                          # the day BEFORE
feat = np.column_stack([feat / feat[: 365].std(axis=0).clip(1e-6), 10.0 * (Dd.dayofweek >= 5)])
nextday = prof.loc[Dd].values
sim = {}
for m in Dd.to_period("M").unique():
    rows_m = np.where(Dd.to_period("M") == m)[0]
    cut = min(m.start_time, C.FINAL_TEST_START)
    arch = np.where(Dd < cut)[0]
    if len(arch) < MIN_ARCHIVE_DAYS:
        continue
    _, j = NearestNeighbors(n_neighbors=N_SIMILAR).fit(feat[arch]).kneighbors(feat[rows_m])
    for r, jj in zip(rows_m, j):
        sim[Dd[r]] = nextday[arch][jj].mean(axis=0)
sim_val = np.array([sim[D][h] if D in sim else np.nan for D, h in zip(T.day, T.hour)])
RULES = {"yesterday": T.yesterday.values, "last_week": T.last_week.values, "mean_4_weekdays": T.mean_4_weekdays.values,
         "similar_days": sim_val}

# ---- assemble, score
rows_s, by_hour = [], []
FR = {}
for split in ("dev_oof", "final"):
    idx = pd.concat(PRED[split]["lgbm"]).index
    F = pd.DataFrame({k: pd.concat(v).reindex(idx) for k, v in PRED[split].items()})
    pos = XA.index.get_indexer(idx)
    for k, v in RULES.items():
        F[k] = v[pos]
    F["actual"] = y.reindex(idx).values
    F = F.dropna().sort_index()
    F.to_csv(OUT / f"predictions_{split}.csv")
    FR[split] = F
    for k in [c for c in F.columns if c != "actual"]:
        rows_s.append({"split": split, "model": k, "n": len(F), **C.metrics(F.actual, F[k])})
        C.log_result(__file__, CFG_NAME, k, split, F.actual, F[k], notes="day-ahead, origin 00:00, 24 hourly targets")
        if split == "final":
            e = (F[k] - F.actual) ** 2
            for h_, v in e.groupby(F.index.hour).mean().items():
                by_hour.append({"model": k, "hour": h_, "RMSE": float(np.sqrt(v))})
S = pd.DataFrame(rows_s)
Tb = S.pivot(index="model", columns="split", values="RMSE")[["dev_oof", "final"]].sort_values("dev_oof")
say(f"\nRMSE (kW) of the 24 hours of the next day, on common rows (dev_oof {len(FR['dev_oof']):,}, final {len(FR['final']):,})\n"
    + Tb.round(4).to_string())
say("\nfinal test, all metrics\n" + S[S.split == "final"].set_index("model")[["MAE", "RMSE", "R2", "CVRMSE_pct", "NRMSE_pct"]].round(3).to_string())
best = Tb.index[0]
Ff = FR["final"]
say(f"\nbest on dev_oof: {best}")
for k in Tb.index:
    if k == best:
        continue
    bt = C.block_bootstrap(Ff.actual, Ff[k], Ff[best], block=24, n_boot=N_BOOT)
    say(f"   {k:16s} vs {best}: {bt['change_pct']:+6.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")
bt = C.block_bootstrap(Ff.actual, Ff["lgbm_wx_oracle"], Ff["lgbm"], block=24, n_boot=N_BOOT)
say(f"   weather (measured, upper bound) vs no weather: {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")

S.to_csv(OUT / "scores.csv", index=False)
BH = pd.DataFrame(by_hour)
BH.to_csv(OUT / "by_hour.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 4))
for k in Tb.index:
    s = BH[BH.model == k].set_index("hour").RMSE
    ax.plot(s.index, s.values, marker="o", ms=3, label=k)
ax.set_xlabel("hour of the next day"); ax.set_ylabel("RMSE (kW)"); ax.set_title("Day-ahead, final test: error by hour")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "01_rmse_by_hour.png", dpi=DPI)
plt.show() if SHOW_PLOTS else plt.close(fig)
(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated  |  {time.time() - t0:.0f} s", flush=True)
