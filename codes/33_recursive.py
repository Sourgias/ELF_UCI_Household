r"""
33_recursive.py  -  one hour ahead at 15-min resolution: recursive (1 model, 4 steps) vs direct (4 models)   (2026-12-16)
=====================================================================================================================
Save as:  ELF_UCI_Household\codes\33_recursive.py      Run: Spyder F5 or PowerShell.  About 15-30 min.
Needs 01 (elf_common >= 1.4).

QUESTION: to forecast the 4 quarters of the next hour, is it better to
    recursive : train ONE 1-step model and feed its own forecast back as input, 4 times
    direct    : train 4 models, one per step ahead (15, 30, 45, 60 min), each from the information at the origin
Do the errors of the recursive model pile up from step to step, or cancel out? Checked with 3 model families.
(Mystakidis et al. 2025, Electr Eng 107:9675, compared the two for 96 steps; here 4 steps, a single house.)

FAIR SET-UP: a recursive model can feed back only what it forecasts, i.e. the active power. So both strategies get
EXACTLY the same inputs: the history of the active power (15-min means) and the calendar of the target quarter.
No reactive power, voltage or sub-meterings (their future is unknown to a recursive model). Hence the scores are below
those of 05 (all 259 features); the 05 direct 15x4 LightGBM is printed only as a reference.
    features at origin O (end of the known data) for a target O+k:
      value now and lags 15 min, 30 min, 1 h, 2 h, 4 h, 1 day, 2 days, 1 week before the step's input time
      rolling mean and std over 1 h, 2 h, 4 h, 1 day; calendar of the target (time of day, weekday, day of year,
      weekend, holiday)
    recursive step k: the 1-step model, with the values of O+1 .. O+k-1 replaced by its own forecasts
    direct step k   : its own model, trained on x(O) -> y(O+k)

MODELS: ridge, lgbm (05 settings), extratrees (bagging of random trees), and mean_3 (average of the three).
SCORES on the same origins (all 4 target quarters known): RMSE per step 1-4, RMSE of the hour mean (mean of the 4
quarters = the next clock hour when the origin ends an hour), error correlation between steps (do they cancel?),
bootstrap of recursive vs direct at step 4 and for the hour mean.

Outputs (results\33_recursive\): scores.csv, predictions_<split>.csv, report.txt, 01_rmse_by_step.png  (+ leaderboard)
"""
import io
import os
import sys
import time

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
sys.path.insert(0, _HERE)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import elf_common as C

# ------------------------------------------------------------------------------------------------ SETTINGS
STEPS = 4                                   # quarters ahead (4 = one hour)
MODELS = ["ridge", "lgbm", "extratrees"]
ET_PARAMS = dict(n_estimators=200, min_samples_leaf=20, max_features=0.5)
LAGS = [0, 1, 3, 7, 15, 95, 191, 671]       # bins back from the input time (now, 15', 30', 1h, 2h, 4h, 1d, 2d, 1w)
ROLLS = [4, 8, 16, 96]                      # windows in bins (1 h, 2 h, 4 h, 1 day), ending at the input time
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed (sub3 standby fix)"
OUT = C.out_dir(__file__)
log = io.StringIO()
CFG = "15x4"                                # split and folds as 15x4 (purge / gap of 3 bins)
COLORS = {"ridge": "#9aa8b8", "lgbm": "#1e7f6a", "extratrees": "#b85f12", "mean_3": "#7f77dd"}


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


# ------------------------------------------------------------------------------------------------ data
C.check_prepared()
b = C.load_table(C.bins_stem(15))
y = b["Global_active_power_mean"].astype(float)          # complete 15-min grid, NaN in gaps
t = y.index
try:
    import holidays
    fr = holidays.France(years=range(t.year.min(), t.year.max() + 2))
    HOL = set(fr.keys())
except ImportError:
    HOL = set()


def calendar(times):
    mod = times.hour * 60 + times.minute
    return {"Time_sin": np.sin(2 * np.pi * mod / 1440.0), "Time_cos": np.cos(2 * np.pi * mod / 1440.0),
            "DayOfWeek_sin": np.sin(2 * np.pi * times.dayofweek / 7.0), "DayOfWeek_cos": np.cos(2 * np.pi * times.dayofweek / 7.0),
            "DayOfYear_sin": np.sin(2 * np.pi * times.dayofyear / 365.25), "DayOfYear_cos": np.cos(2 * np.pi * times.dayofyear / 365.25),
            "Is_Weekend": (times.dayofweek >= 5).astype(int), "Is_Holiday": np.isin(times.date, list(HOL)).astype(int)}


def features(k, preds=None):
    """Features for target O+k, for every origin O of the grid. Input time = O+k-1.
    preds: {m: array over origins} = forecasts of O+m (m = 1..k-1); None -> actual values (direct / training)."""
    n = len(y)
    yv = y.to_numpy()
    out = {}

    def val(m):                               # value at O+m for every origin O (m <= k-1)
        if m <= 0 or preds is None:
            return pd.Series(yv, index=t).shift(-m).to_numpy()
        return preds[m]

    for L in LAGS:
        out[f"lag_{L}"] = val(k - 1 - L)
    s = pd.Series(yv, index=t)
    for w in ROLLS:
        # window = O+k-w .. O+k-1 ; actual part = O+k-w .. O (when preds), predicted part = O+1 .. O+k-1
        if preds is None or k == 1:
            r = s.shift(-(k - 1)).rolling(w, min_periods=w)
            out[f"roll_mean_{w}"], out[f"roll_std_{w}"] = r.mean().to_numpy(), r.std().to_numpy()
        else:
            na = w - (k - 1)
            ra = s.rolling(na, min_periods=na)
            s1 = ra.sum().to_numpy() + sum(preds[m] for m in range(1, k))
            s2 = (s ** 2).rolling(na, min_periods=na).sum().to_numpy() + sum(preds[m] ** 2 for m in range(1, k))
            mean = s1 / w
            out[f"roll_mean_{w}"] = mean
            out[f"roll_std_{w}"] = np.sqrt(np.clip((s2 - w * mean ** 2) / (w - 1), 0, None))
    cal = calendar(t + np.timedelta64(15 * k, "m"))
    out.update({c: np.asarray(v) for c, v in cal.items()})
    return pd.DataFrame(out, index=t)


X1 = features(1)
targets = pd.DataFrame({k: y.shift(-k) for k in range(1, STEPS + 1)}, index=t)
Xd = {}                                                        # direct-k inputs: info up to O, calendar of O+k
for k in range(1, STEPS + 1):
    Xd[k] = X1.copy()
    for c_, v in calendar(t + np.timedelta64(15 * k, "m")).items():
        Xd[k][c_] = np.asarray(v)
ok = X1.notna().all(axis=1) & targets.notna().all(axis=1)
idx = t[ok]
say(f"origins with full history and all {STEPS} target quarters: {ok.sum():,} | features {X1.shape[1]} "
    f"(active-power history + calendar only)")
dev, fin = C.split_dev_final(idx, CFG)
dev_pos = np.where(dev)[0]
folds = [(dev_pos[tr], dev_pos[te]) for tr, te in C.time_folds(len(dev_pos), CFG)]
splits = [("dev_oof", f) for f in folds] + [("final", (dev_pos, np.where(fin)[0]))]


# ------------------------------------------------------------------------------------------------ models
def make_est(name):
    if name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(alpha=C.RIDGE_ALPHA))
    if name == "lgbm":
        g = C.GBM_PARAMS
        if C.gbm_name() == "lgbm":
            import lightgbm as lgb
            return lgb.LGBMRegressor(**g, random_state=C.RANDOM_STATE, n_jobs=-1, verbose=-1)
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=g["n_estimators"], learning_rate=g["learning_rate"],
                                             max_leaf_nodes=g["num_leaves"], min_samples_leaf=g["min_child_samples"],
                                             l2_regularization=g["reg_lambda"], early_stopping=False, random_state=C.RANDOM_STATE)
    if name == "extratrees":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(**ET_PARAMS, random_state=C.RANDOM_STATE, n_jobs=-1)
    raise ValueError(name)


C.banner(f"33_recursive  |  {STEPS} steps of 15 min  |  models {MODELS} + mean_3  |  elf_common v{C.VERSION}")
P = {s_: {} for s_ in ("dev_oof", "final")}                   # P[split][(model, strategy, k)] = list of Series
for name in MODELS:
    t0 = time.time()
    for split, (tr_rows, te_rows) in splits:
        tr, te = idx[tr_rows], idx[te_rows]
        pos = t.get_indexer(te)
        one_step = None
        for k in range(1, STEPS + 1):                          # direct: one model per step
            est = make_est(name).fit(Xd[k].loc[tr], targets.loc[tr, k])
            P[split].setdefault((name, "direct", k), []).append(pd.Series(est.predict(Xd[k].loc[te]), index=te))
            if k == 1:
                one_step = est                                 # direct step 1 = the recursive 1-step model
        preds = {}
        for k in range(1, STEPS + 1):                          # recursive: the 1-step model fed its own forecasts
            Xk = X1 if k == 1 else features(k, {m: preds[m] for m in range(1, k)})
            pk = np.full(len(t), np.nan)
            pk[pos] = one_step.predict(Xk.iloc[pos])
            preds[k] = pk
            P[split].setdefault((name, "recursive", k), []).append(pd.Series(pk[pos], index=te))
    print(f"   {name}: all folds + final done ({time.time() - t0:.0f} s)")
for split in P:
    for key in list(P[split]):
        P[split][key] = pd.concat(P[split][key]).sort_index()
    for strat in ("direct", "recursive"):
        for k in range(1, STEPS + 1):
            P[split][("mean_3", strat, k)] = sum(P[split][(m, strat, k)] for m in MODELS) / len(MODELS)

# ------------------------------------------------------------------------------------------------ scores
ALL = MODELS + ["mean_3"]
rows = []
for split in ("dev_oof", "final"):
    common = P[split][(MODELS[0], "direct", 1)].index
    Y = targets.loc[common]
    out = pd.DataFrame(index=common)
    for k in range(1, STEPS + 1):
        out[f"actual_{k}"] = Y[k]
    out["actual_hour"] = Y.mean(axis=1)
    for m in ALL:
        for s in ("direct", "recursive"):
            for k in range(1, STEPS + 1):
                out[f"{m}_{s}_{k}"] = P[split][(m, s, k)].loc[common]
                rows.append({"split": split, "model": m, "strategy": s, "target": f"step {k}",
                             **C.metrics(Y[k], out[f"{m}_{s}_{k}"])})
            out[f"{m}_{s}_hour"] = out[[f"{m}_{s}_{k}" for k in range(1, STEPS + 1)]].mean(axis=1)
            rows.append({"split": split, "model": m, "strategy": s, "target": "hour mean",
                         **C.metrics(out["actual_hour"], out[f"{m}_{s}_hour"])})
            if split == "final":
                C.log_result(__file__, "15x4", f"{m}_{s}_step{STEPS}", split, Y[STEPS], out[f"{m}_{s}_{STEPS}"],
                             notes="active-power history + calendar only (fair recursive vs direct)")
    out.to_csv(OUT / f"predictions_{split}.csv")
    if split == "final":
        FIN = out
scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)

for split in ("dev_oof", "final"):
    T = scores[scores.split == split].pivot_table(index=["model", "strategy"], columns="target", values="RMSE")
    T = T[[f"step {k}" for k in range(1, STEPS + 1)] + ["hour mean"]]
    say(f"\nRMSE (kW), {split}:\n" + T.round(4).to_string())

say("\nRecursive vs direct (final, bootstrap by day):")
for m in ALL:
    for tgt, col in ((f"step {STEPS}", str(STEPS)), ("hour mean", "hour")):
        yy = FIN[f"actual_{col}"]
        bt = C.block_bootstrap(yy, FIN[f"{m}_recursive_{col}"], FIN[f"{m}_direct_{col}"], block=96, n_boot=N_BOOT)
        say(f"   {m:10s} {tgt:9s}: recursive vs direct {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")

say("\nDo the errors cancel? (final, recursive) correlation of the errors of step 1 with steps 2-4,"
    " and hour-mean RMSE vs mean of the step RMSEs:")
for m in ALL:
    for s in ("recursive", "direct"):
        E = np.column_stack([FIN[f"{m}_{s}_{k}"] - FIN[f"actual_{k}"] for k in range(1, STEPS + 1)])
        cor = [np.corrcoef(E[:, 0], E[:, j])[0, 1] for j in range(1, STEPS)]
        step_rmse = np.sqrt((E ** 2).mean(axis=0))
        hour_rmse = C.metrics(FIN["actual_hour"], FIN[f"{m}_{s}_hour"])["RMSE"]
        say(f"   {m:10s} {s:9s}: corr(e1, e2..e{STEPS}) " + ", ".join(f"{c:+.2f}" for c in cor)
            + f" | step RMSE {', '.join(f'{v:.3f}' for v in step_rmse)} | hour-mean RMSE {hour_rmse:.3f}")

ref = C.P.RESULTS_DIR / "05_baseline_models" / "predictions_15x4_final.csv"
if ref.exists():
    r = pd.read_csv(ref, index_col=0, parse_dates=True)
    g = next((x for x in ("lgbm", "histgb") if x in r.columns), None)
    yc = next((x for x in ("actual", "y") if x in r.columns), None)
    if g and yc:
        say(f"\nReference: 05 direct 15x4 {g} with ALL 259 features (its own rows): RMSE "
            f"{C.metrics(r[yc], r[g])['RMSE']:.4f}")

# ---------------------------------------------------------------- plot
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
s = scores[scores.split == "final"]
for m in ALL:
    for st, ls in (("direct", "-"), ("recursive", "--")):
        v = s[(s.model == m) & (s.strategy == st) & s.target.str.startswith("step")].sort_values("target")
        ax[0].plot(range(1, STEPS + 1), v.RMSE, ls, marker="o", color=COLORS[m], label=f"{m} {st}")
ax[0].set_xticks(range(1, STEPS + 1)); ax[0].set_xticklabels([f"+{15 * k}'" for k in range(1, STEPS + 1)])
ax[0].set_xlabel("step ahead"); ax[0].set_ylabel("RMSE (kW)"); ax[0].set_title("Error per step (final test)")
ax[0].legend(fontsize=7, ncol=2)
h = s[s.target == "hour mean"].pivot(index="model", columns="strategy", values="RMSE").loc[ALL]
xx = np.arange(len(ALL))
ax[1].bar(xx - 0.2, h["direct"], 0.4, color="#9aa8b8", label="direct")
ax[1].bar(xx + 0.2, h["recursive"], 0.4, color="#1e7f6a", label="recursive")
ax[1].set_xticks(xx); ax[1].set_xticklabels(ALL); ax[1].set_ylabel("RMSE (kW)")
ax[1].set_ylim(h.min().min() * 0.95, h.max().max() * 1.02); ax[1].set_title("Mean of the next hour (final test)")
ax[1].legend(fontsize=8)
finish(fig, "01_rmse_by_step.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
