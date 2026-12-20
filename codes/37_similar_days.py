r"""
37_similar_days.py  -  similar moments (analog ensemble): what happened next the last times the house looked like this?
=========================================================================================================================
Save as:  ELF_UCI_Household\codes\37_similar_days.py      Run: Spyder F5 or PowerShell (python -u).  About 10-25 min.
Needs:    01 (elf_common >= 1.4). For the blends: results\32_reconciliation\predictions_<config>_<split>.csv (run 32).

IDEA (as grid-monitor-28 script 60; Delle Monache et al. 2013, Monthly Weather Review 141(10))
  For the moment t, describe "how the house looks now" with a few numbers: the last bins of active power (the
  pattern of the last hour), optionally the time of day and the day type. Each number is divided by its spread.
  The N past moments closest to now are the "analogs"; what came AFTER them (their target) is the forecast:
      forecast = mean (or median) of the N analogs' targets        spread = their 5%-95% width
  No model is trained: the method only looks up the archive.

THE ARCHIVE (no look-ahead)
  For the rows of month M the archive holds only rows whose TARGET is known before the 1st of M.
  For the final test the archive stops at the end of development (like every model here, trained on dev only).
  Months with less than MIN_ARCHIVE_DAYS of archive get no analog (those rows are left out of every comparison).

THE GRID (chosen on dev_oof only: the out-of-fold rows of the 4 forward folds, as every script)
  predictors : P1 pattern only | P2 + time of day | P3 + time of day + day type (weekend / holiday)
  N analogs  : 10, 25, 50          aggregation : mean | median

CANDIDATES vs the final model of 32 (tuned_mint_nonneg), on the SAME rows
  SD        similar days alone (the grid winner)
  BL50      50/50 blend with 32
  BLW       blend w*SD + (1-w)*32, w in 0, 0.05 .. 1 chosen on dev_oof
  K1        LightGBM (05 settings) + 2 new inputs: analog mean and spread (stacking, as #28 script 63),
            compared with the same LightGBM refitted on the same rows without them (R)

RULE, WRITTEN BEFORE RUNNING
  A candidate counts as BETTER only if it beats its reference on dev_oof by more than 1% AND the bootstrap
  95% CI of the final test lies below 0. Expectation (from #28: similar days alone clearly worse, blends and
  stacking no clear difference): SD clearly worse than 32, BLW weight near 0, K1 within +-1% of R.

Outputs (results\37_similar_days\): grid.csv, scores.csv, compare.csv, predictions_<config>_<split>.csv,
    report.txt, 01_rmse.png   (+ leaderboard rows)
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
import paths as P

# ------------------------------------------------------------------------------------------------ SETTINGS
CONFIGS = ["15x1", "60x1"]
PATTERN_HOURS = 1.0                   # the pattern = active power of the last hour (15x1: 4 bins, 60x1: 1 bin + see below)
PATTERN_MIN_BINS = 3                  # at least this many bins in the pattern (60x1: the last 3 hours)
DAYTYPE_WEIGHT = 10.0                 # P3: a big weight = "only days of the same type", softly
N_ANALOGS = [10, 25, 50]
AGGS = ["mean", "median"]
MIN_ARCHIVE_DAYS = 180
REF_DIR = "32_reconciliation"
REF_COL = "tuned_mint_nonneg"
RUN_STACKING = True                   # K1 vs R: two extra LightGBM protocols per config
WIN_PCT = 1.0                         # the rule: more than 1% better on dev_oof ...
N_BOOT = 1000
OVERWRITE = False                     # True: run again even if scores.csv exists
SHOW_PLOTS = False
DPI = 150
# -----------------------------------------------------------------------------------------------------------
warnings.filterwarnings("ignore", category=RuntimeWarning)    # percentiles of rows with no analog (NaN)
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed"
OUT = C.out_dir(__file__)
log = io.StringIO()
PRED = ["P1 pattern", "P2 + time of day", "P3 + time of day + day type"]


def say(*a):
    print(*a, flush=True)
    print(*a, file=log)


def situation(d, pset):
    """The numbers that describe 'the house now' at each row (all known at the forecast moment)."""
    c = d["cfg"]
    b = C.load_table(C.bins_stem(c["res"]))["Global_active_power_mean"]
    k = max(PATTERN_MIN_BINS, int(round(PATTERN_HOURS * 60 / c["res"])))
    S = pd.DataFrame({f"p{j}": b.shift(j) for j in range(k)}).reindex(d["X"].index)   # p0 = the last known bin
    if pset >= 1:
        S["tod_sin"], S["tod_cos"] = d["X"]["Time_sin"], d["X"]["Time_cos"]
    if pset >= 2:
        S["daytype"] = ((d["X"]["Is_Weekend"] + d["X"]["Is_Holiday"]) > 0).astype(float)
    return S


def scaled(S, first_year):
    """Divide each column by its spread (measured on the first year only); day type gets DAYTYPE_WEIGHT."""
    sd = S[first_year].std().replace(0, 1.0)
    Z = S / sd
    if "daytype" in Z:
        Z["daytype"] = S["daytype"] * DAYTYPE_WEIGHT
    return Z


def analogs(Z, y, dev_end, n_max, lead_min):
    """Monthly walk-forward look-up. Returns for every row the targets of its n_max nearest analogs (sorted by
    distance), as an array (rows, n_max); NaN rows where the archive is too short."""
    idx = Z.index
    tgt_time = idx + pd.Timedelta(minutes=int(lead_min))
    out = np.full((len(idx), n_max), np.nan)
    months = idx.to_period("M")
    final_start = C.FINAL_TEST_START
    for m in months.unique():
        rows = np.where(months == m)[0]
        cut = min(m.start_time, final_start)
        arch = np.where((tgt_time < cut) & (idx < dev_end))[0]
        if len(arch) == 0 or (idx[arch[-1]] - idx[arch[0]]).days < MIN_ARCHIVE_DAYS:
            continue
        nn = NearestNeighbors(n_neighbors=n_max).fit(Z.values[arch])
        _, j = nn.kneighbors(Z.values[rows])
        out[rows] = y.values[arch][j]
    return out


def forecast(T, n, agg):
    t = T[:, :n]
    return np.mean(t, axis=1) if agg == "mean" else np.median(t, axis=1)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def compare(name, cfgname, split_y, pa, pb, block, dev_y, dev_a, dev_b, label_b):
    dv = 100 * (rmse(dev_a, dev_y) / rmse(dev_b, dev_y) - 1)
    bt = C.block_bootstrap(split_y, pa, pb, block=block, n_boot=N_BOOT)
    better = dv < -WIN_PCT and bt["ci_high"] < 0
    worse = bt["ci_low"] > 0
    verdict = "BETTER" if better else ("clearly WORSE" if worse else "no clear gain")
    say(f"   {name:6s} vs {label_b:18s} dev_oof {dv:+6.2f}% | final {bt['change_pct']:+6.2f}%  "
        f"95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}  -> {verdict}")
    return {"config": cfgname, "candidate": name, "reference": label_b, "dev_oof_pct": dv, "final_pct": bt["change_pct"],
            "ci_low": bt["ci_low"], "ci_high": bt["ci_high"], "verdict": verdict}


# ------------------------------------------------------------------------------------------------ main
if (OUT / "scores.csv").exists() and not OVERWRITE:
    print(f"{OUT / 'scores.csv'} exists. Set OVERWRITE = True to run again.")
    sys.exit()

C.banner(f"37_similar_days  |  configs {CONFIGS}  |  model for K1: {C.gbm_name()}  |  elf_common v{C.VERSION}")
grid_rows, score_rows, cmp_rows = [], [], []
for name in CONFIGS:
    t0 = time.time()
    d = C.make_dataset(name)
    X, y, c = d["X"], d["Y"]["active"], d["cfg"]
    spd = c["spd"]
    dev, fin = C.split_dev_final(X.index, name)
    dev_pos = np.where(dev)[0]
    oof_pos = np.concatenate([dev_pos[te] for _, te in C.time_folds(len(dev_pos), name)])
    first_year = X.index < X.index[0] + pd.Timedelta(days=365)
    dev_end = X.index[dev_pos[-1]] + pd.Timedelta(minutes=1)

    # ---- 1. the grid, on dev_oof
    T = {}
    for k, pn in enumerate(PRED):
        Z = scaled(situation(d, k), first_year)
        T[pn] = analogs(Z, y, dev_end, max(N_ANALOGS), c["lead_min"])
    ok_oof = oof_pos[~np.isnan(T[PRED[0]][oof_pos, 0])]
    for pn in PRED:
        for n in N_ANALOGS:
            for agg in AGGS:
                p = forecast(T[pn][ok_oof], n, agg)
                grid_rows.append({"config": name, "predictors": pn, "N": n, "agg": agg, "dev_oof_rmse": rmse(p, y.values[ok_oof])})
    G = pd.DataFrame([g for g in grid_rows if g["config"] == name]).sort_values("dev_oof_rmse")
    best = G.iloc[0]
    say(f"\n[{name}] analog coverage: dev_oof {len(ok_oof):,}/{len(oof_pos):,} rows | grid (dev_oof RMSE, best 5):\n"
        + G.head(5).round(4).to_string(index=False))
    Tb = T[best["predictors"]]
    sd_all = pd.Series(forecast(Tb, int(best["N"]), best["agg"]), index=X.index)
    nb = int(best["N"])
    spread_all = pd.Series(np.nanpercentile(Tb[:, :nb], 95, axis=1) - np.nanpercentile(Tb[:, :nb], 5, axis=1), index=X.index)

    # ---- 2. read 32's final model
    R = {}
    for split in ("dev_oof", "final"):
        f = P.RESULTS_DIR / REF_DIR / f"predictions_{name}_{split}.csv"
        R[split] = pd.read_csv(f, index_col=0, parse_dates=True)[REF_COL] if f.exists() else None
    have_ref = all(v is not None for v in R.values())
    if not have_ref:
        say(f"   [{name}] {REF_DIR} predictions not found: blends skipped (run 32 first)")

    # ---- 3. the candidates on common rows
    P_ = {}
    for split, pos in (("dev_oof", oof_pos), ("final", np.where(fin)[0])):
        ix = X.index[pos]
        D = pd.DataFrame({"actual": y.loc[ix], "SD": sd_all.loc[ix]})
        if have_ref:
            D["ref32"] = R[split].reindex(ix)
        P_[split] = D.dropna()
    if have_ref:
        Dd = P_["dev_oof"]
        ws = np.round(np.arange(0, 1.0001, 0.05), 2)
        w = float(ws[np.argmin([rmse(wi * Dd.SD + (1 - wi) * Dd.ref32, Dd.actual) for wi in ws])])
        say(f"   BLW: weight of similar days chosen on dev_oof = {w:.2f}")
        for D in P_.values():
            D["BL50"] = 0.5 * D.SD + 0.5 * D.ref32
            D["BLW"] = w * D.SD + (1 - w) * D.ref32

    # ---- 4. stacking K1 vs R (LightGBM 05 settings, same rows: those that have an analog)
    if RUN_STACKING:
        rows = sd_all.notna()
        Xs = X[rows]
        Xk = Xs.assign(analog_mean=sd_all[rows], analog_spread=spread_all[rows])
        fp = C.model_fp("gbm")
        r_R = C.run_protocol(fp, Xs, y[rows], name, label="R ", verbose=False)
        r_K = C.run_protocol(fp, Xk, y[rows], name, label="K1", verbose=False)
        for split, key in (("dev_oof", "oof"), ("final", "final")):
            D = P_[split]
            D["R_lgbm"], D["K1"] = r_R[key].reindex(D.index), r_K[key].reindex(D.index)
            P_[split] = D.dropna()

    # ---- 5. scores, comparisons, files
    for split, D in P_.items():
        D.to_csv(OUT / f"predictions_{name}_{split}.csv")
        for col in [k for k in D.columns if k != "actual"]:
            score_rows.append({"config": name, "split": split, "model": col, "n": len(D), **C.metrics(D.actual, D[col])})
            if col != "ref32":
                C.log_result(__file__, name, col, split, D.actual, D[col], notes=f"similar days: {best['predictors']}, N {nb}, {best['agg']}")
    S = pd.DataFrame([s for s in score_rows if s["config"] == name]).pivot(index="model", columns="split", values="RMSE")
    say(f"\n[{name}] RMSE (kW) on common rows (dev_oof {len(P_['dev_oof']):,}, final {len(P_['final']):,}):\n" + S.round(4).to_string())
    Dd, Df = P_["dev_oof"], P_["final"]
    if have_ref:
        for cand in ["SD", "BL50", "BLW"]:
            cmp_rows.append(compare(cand, name, Df.actual, Df[cand], Df.ref32, spd, Dd.actual, Dd[cand], Dd.ref32, "32 tuned_mint_nonneg"))
    if RUN_STACKING:
        cmp_rows.append(compare("K1", name, Df.actual, Df.K1, Df.R_lgbm, spd, Dd.actual, Dd.K1, Dd.R_lgbm, "R (same LightGBM)"))
        e = [np.corrcoef(Df.actual - Df.SD, Df.actual - Df[m])[0, 1] for m in (["ref32"] if have_ref else []) + ["R_lgbm"]]
        say(f"   error correlation of similar days with " + " / ".join(f"{v:.2f}" for v in e) + (" (32 / LightGBM)" if have_ref else ""))
    say(f"   [{name}] done in {time.time() - t0:.0f} s")

pd.DataFrame(grid_rows).to_csv(OUT / "grid.csv", index=False)
pd.DataFrame(score_rows).to_csv(OUT / "scores.csv", index=False)
pd.DataFrame(cmp_rows).to_csv(OUT / "compare.csv", index=False)

if cmp_rows:
    K = pd.DataFrame(cmp_rows)
    fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5.5 * len(CONFIGS), 4), squeeze=False)
    for a, name in zip(ax[0], CONFIGS):
        k = K[K.config == name]
        a.barh(k.candidate, k.final_pct, xerr=[k.final_pct - k.ci_low, k.ci_high - k.final_pct],
               color=["#B85F12" if v > 0 else "#1E7F6A" for v in k.final_pct])
        a.axvline(0, color="k", lw=1)
        a.set_title(f"{name}: final test, change vs reference (%)")
    fig.tight_layout()
    fig.savefig(OUT / "01_rmse.png", dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated", flush=True)
