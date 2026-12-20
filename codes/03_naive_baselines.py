r"""
03_naive_baselines.py  -  how far do simple rules get, without machine learning?   (2026-12-01)
==============================================================================================
Save as:  ELF_UCI_Household\codes\03_naive_baselines.py      Run: Spyder, F5.  About a minute. Needs 01_build_dataset.py.

Every model result only means something relative to these. Same target, same rows as the models (elf_common.make_dataset).

BASELINES (total active power, kW):
  persistence              value of the last known bin
  last_hour_mean           mean of the bins of the last hour       (= persistence at 60 min)
  last_day_mean            mean of the bins of the last 24 hours
  same_slot_yesterday      the target bin, one day earlier
  same_slot_last_week      the target bin, seven days earlier
  mean_4_same_weekdays     mean of the target slot 7, 14, 21, 28 days back
  profile_week             mean of the training rows for this weekday x time of day          (fitted)
  profile_weekend          same, only weekday-vs-weekend x time of day                         (fitted)
  profile_month            mean of the training rows for this month x time of day              (fitted)
  ols_blend                least squares on persistence + profile_week + mean_4_same_weekdays  (fitted, 3 coefficients + constant)

HOW THEY ARE SCORED (no peeking at the final test):
  dev_oof : forward-chaining folds inside the development set (elf_common.time_folds). Fitted baselines are fitted on the
            earlier folds only; every baseline is scored on the SAME rows (the rows of folds 2..5).
  final   : fitted baselines are fitted on the whole development set and scored once on the final test.
  The BEST baseline of each config is chosen on dev_oof, then reported on the final test (old baselines.py chose it on the test).

Outputs (results\03_naive_baselines\):
  baselines_scores.csv            every baseline x config x split
  best_baseline.json              the chosen best baseline per config (used by later scripts as the reference)
  predictions_<config>_final.csv  the baseline forecasts on the final test (+ actual)
  baselines_report.txt            tables, skill scores, bootstrap best vs persistence
  01_rmse_final.png, 02_rmse_by_hour.png, 03_example_week.png
Every row also goes to results\leaderboard.csv.
"""
import io
import sys

try:
    _HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
except NameError:
    _HERE = __import__("os").getcwd()
sys.path.insert(0, _HERE)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import elf_common as C

# ------------------------------------------------------------------------------------------------ SETTINGS
CONFIGS = ["15x1", "60x1", "15x4"]
SHOW_PLOTS = True
N_BOOT = 1000
DPI = 150
# -----------------------------------------------------------------------------------------------------------

OUT = C.out_dir(__file__)
log = io.StringIO()
FITTED = ["profile_week", "profile_weekend", "profile_month", "ols_blend"]


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


def rule_baselines(name):
    """Baselines that need no fitting, on the rows of make_dataset(name)."""
    d = C.make_dataset(name, verbose=False)
    c = d["cfg"]
    b = C.load_table(C.P.PREPARED_DIR / f"bins_{c['res']}min")
    ga = b["Global_active_power_mean"]                       # on the complete grid -> shifts are true time shifts
    spd, H = c["spd"], c["horizon"]
    hour_bins, day_bins = max(int(60 / c["res"]), 1), spd
    R = pd.DataFrame(index=b.index)
    R["persistence"] = ga
    R["last_hour_mean"] = ga.rolling(hour_bins, min_periods=hour_bins).mean()
    R["last_day_mean"] = ga.rolling(day_bins, min_periods=int(0.9 * day_bins)).mean()
    R["same_slot_yesterday"] = ga.shift(spd - H)
    R["same_slot_last_week"] = ga.shift(7 * spd - H)
    R["mean_4_same_weekdays"] = pd.concat([ga.shift(k * 7 * spd - H) for k in (1, 2, 3, 4)], axis=1).mean(axis=1, skipna=False)
    R = R.reindex(d["X"].index)
    # keys of the TARGET bin (for the profiles)
    tt = R.index + np.timedelta64(int(c["lead_min"]), "m")
    keys = pd.DataFrame({"week": tt.dayofweek * 1440 + tt.hour * 60 + tt.minute,
                         "weekend": (tt.dayofweek >= 5).astype(int) * 1440 + tt.hour * 60 + tt.minute,
                         "month": tt.month * 1440 + tt.hour * 60 + tt.minute}, index=R.index)
    return d, R, keys


def fit_predict(R, keys, y, tr, te):
    """Fitted baselines: learn on rows `tr`, predict rows `te` (boolean masks). Returns DataFrame for the te rows."""
    out = pd.DataFrame(index=R.index[te])
    ytr = y[tr]
    for k in ("week", "weekend", "month"):
        prof = ytr.groupby(keys[k][tr]).mean()
        out[f"profile_{k}"] = keys[k][te].map(prof).fillna(ytr.mean()).values
    # OLS blend: persistence + profile_week + mean_4_same_weekdays; the profile for the training rows is in-sample (as before)
    pw_tr = keys["week"][tr].map(ytr.groupby(keys["week"][tr]).mean()).values
    A = np.column_stack([R["persistence"][tr].values, pw_tr, R["mean_4_same_weekdays"][tr].values, np.ones(tr.sum())])
    ok = ~np.isnan(A).any(axis=1)
    coef, *_ = np.linalg.lstsq(A[ok], ytr.values[ok], rcond=None)
    B = np.column_stack([R["persistence"][te].values, out["profile_week"].values, R["mean_4_same_weekdays"][te].values, np.ones(te.sum())])
    out["ols_blend"] = B @ coef
    return out, coef


C.banner(f"03_naive_baselines  |  configs {CONFIGS}  |  final test from {C.FINAL_TEST_START}")
rows, best, preds_final = [], {}, {}
for name in CONFIGS:
    d, R, keys = rule_baselines(name)
    y = d["Y"]["active"]
    dev, fin = C.split_dev_final(y.index, name)
    n_dev = int(dev.sum())
    dev_idx = np.where(dev)[0]

    # ---- dev_oof
    oof = pd.DataFrame(index=y.index[dev], columns=FITTED, dtype=float)
    for tr_i, te_i in C.time_folds(n_dev, name):
        tr = np.zeros(len(y), bool); tr[dev_idx[tr_i]] = True
        te = np.zeros(len(y), bool); te[dev_idx[te_i]] = True
        p, _ = fit_predict(R, keys, y, tr, te)
        oof.loc[p.index, FITTED] = p.values
    D = pd.concat([R[dev], oof], axis=1)
    common = D.notna().all(axis=1).values                     # identical rows for every baseline
    yd = y[dev][common]
    # ---- final
    pf, coef = fit_predict(R, keys, y, dev, fin)
    F = pd.concat([R[fin], pf], axis=1)
    assert F.notna().all().all(), "a baseline is missing on the final test"
    yf = y[fin]

    say(f"\n[{name}]  dev_oof rows {common.sum():,} (same rows for all) | final rows {len(yf):,} | "
        f"ols_blend (final fit): persistence {coef[0]:.3f}, profile_week {coef[1]:.3f}, mean_4_weeks {coef[2]:.3f}, constant {coef[3]:.3f}")
    for split, Mx, yy in (("dev_oof", D[common], yd), ("final", F, yf)):
        for col in Mx.columns:
            m = C.metrics(yy, Mx[col])
            rows.append({"config": name, "split": split, "baseline": col, "rows": len(yy), **m})
            C.log_result(__file__, name, f"baseline_{col}", split, yy, Mx[col], notes="no ML")
    T = pd.DataFrame([r for r in rows if r["config"] == name])
    piv = T.pivot(index="baseline", columns="split", values="RMSE")[["dev_oof", "final"]].sort_values("dev_oof")
    bname = piv.index[0]
    best[name] = bname
    piv["skill_vs_persistence_final"] = 1 - piv["final"] / piv.loc["persistence", "final"]
    say(piv.round(4).to_string())
    bt = C.block_bootstrap(yf, F[bname], F["persistence"], block=d["cfg"]["spd"], n_boot=N_BOOT)
    say(f"   best on dev_oof: {bname} | final RMSE {piv.loc[bname, 'final']:.4f} vs persistence {piv.loc['persistence', 'final']:.4f} "
        f"({bt['change_pct']:+.2f}%, 95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}, day-block bootstrap)")
    F.assign(actual=yf).to_csv(OUT / f"predictions_{name}_final.csv")
    preds_final[name] = F.assign(actual=yf)

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "baselines_scores.csv", index=False)
C.save_json(best, OUT / "best_baseline.json")

# ---------------------------------------------------------------- plots
order = scores[(scores.split == "final") & (scores.config == CONFIGS[0])].sort_values("RMSE")["baseline"].tolist()
fig, ax = plt.subplots(figsize=(11, 4.5))
w = 0.8 / len(CONFIGS)
for i, name in enumerate(CONFIGS):
    s = scores[(scores.split == "final") & (scores.config == name)].set_index("baseline").loc[order, "RMSE"]
    ax.bar(np.arange(len(order)) + i * w, s.values, width=w, label=name)
ax.set_xticks(np.arange(len(order)) + w * (len(CONFIGS) - 1) / 2); ax.set_xticklabels(order, rotation=30, ha="right")
ax.set_ylabel("RMSE on the final test (kW)"); ax.set_title("Simple rules, final test (lower is better)"); ax.legend()
finish(fig, "01_rmse_final.png")

fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5 * len(CONFIGS), 4), sharey=True)
for a, name in zip(np.atleast_1d(ax), CONFIGS):
    F = preds_final[name]
    th = (F.index + np.timedelta64(int(C.cfg(name)["lead_min"]), "m")).hour
    for col in dict.fromkeys(["persistence", best[name], "profile_week"]):
        e = ((F[col] - F["actual"]) ** 2).groupby(th).mean() ** 0.5
        a.plot(e.index, e.values, marker=".", label=col)
    a.set_title(name); a.set_xlabel("hour of the target bin"); a.set_xticks(range(0, 24, 3))
np.atleast_1d(ax)[0].set_ylabel("RMSE (kW)"); np.atleast_1d(ax)[-1].legend(fontsize=8)
fig.suptitle("Where do the simple rules fail? RMSE by hour, final test")
finish(fig, "02_rmse_by_hour.png")

F = preds_final[CONFIGS[0]].loc["2010-03-01":"2010-03-07"]
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(F.index, F["actual"], color="#222", lw=1.2, label="actual")
for col in dict.fromkeys(["persistence", best[CONFIGS[0]], "profile_week"]):
    ax.plot(F.index, F[col], lw=0.9, alpha=0.85, label=col)
ax.set_ylabel("kW"); ax.set_title(f"{CONFIGS[0]}: one week of the final test (1-7 March 2010)"); ax.legend(fontsize=8)
finish(fig, "03_example_week.png")

(OUT / "baselines_report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}: baselines_scores.csv, best_baseline.json, predictions_*_final.csv, baselines_report.txt, 3 plots"
      f"\nLeaderboard: {C.P.LEADERBOARD}")
