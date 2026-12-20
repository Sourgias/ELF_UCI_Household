r"""
05_baseline_models.py  -  the official starting point: one linear and one boosting model, NO tuning   (2026-12-01)
===================================================================================================================
Save as:  ELF_UCI_Household\codes\05_baseline_models.py      Run: Spyder, F5.  About 3-6 minutes. Needs 01 (elf_common >= 1.2).

QUESTION: with the full protocol (not the quick screening of 04), how good are a plain linear model and a boosting model
with sensible fixed settings? Every later experiment (weather, tuning, data setups, two-stage, bottom-up, physics) is
compared with THESE numbers, on the same rows.

MODELS (feature set v1, no weather; target = total active power, kW):
    ridge   : StandardScaler + Ridge(alpha = RIDGE_ALPHA)
    gbm     : LightGBM with the fixed settings GBM_PARAMS (falls back to scikit-learn HistGradientBoosting if
              lightgbm is not installed; the name in the outputs says which one ran)
REFERENCES on the same rows: persistence, ols_blend (best simple rule of 03, refitted inside each fold / on all dev).

PROTOCOL (elf_common.run_protocol): dev_oof = 4 forward-chaining folds inside the development set;
final = fit on the whole development set, final test predicted once. Choices are made on dev_oof only.

Outputs (results\05_baseline_models\):
    scores.csv                      model x config x split: MAE, RMSE, R2, CVRMSE, NRMSE, bias, skill vs references
    predictions_<config>_<split>.csv   predictions of all models + references + actual (dev_oof and final)
    report.txt                      tables + day-block bootstrap of each model vs ols_blend on the final test
    01_rmse.png, 02_rmse_by_hour.png, 03_example_day.png
Rows also go to results\leaderboard.csv.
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
RIDGE_ALPHA = 1.0
GBM_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0)
N_FOLDS = 4
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.2", "elf_common.py v1.2 or newer is needed (run_protocol, model_fp)"
OUT = C.out_dir(__file__)
log = io.StringIO()


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


GBM_NAME = C.gbm_name()
MODELS = {"ridge": C.model_fp("ridge", alpha=RIDGE_ALPHA), GBM_NAME: C.model_fp("gbm", **GBM_PARAMS)}


def refs_oof(d, X, config):
    """References predicted exactly like the models: ols_blend refitted on the training part of each fold."""
    dev, fin = C.split_dev_final(X.index, config)
    Xd = X[dev]
    parts = []
    for tr, te in C.time_folds(len(Xd), config, N_FOLDS):
        parts.append(C.ols_blend_forecast(d, Xd.index[tr], Xd.index[te]))
    ob_oof = pd.concat(parts)
    ob_fin = C.ols_blend_forecast(d, Xd.index, X.index[fin])
    pers = d["naive"]["naive_persistence"]
    return {"oof": {"persistence": pers.loc[ob_oof.index], "ols_blend": ob_oof},
            "final": {"persistence": pers.loc[ob_fin.index], "ols_blend": ob_fin}}


C.banner(f"05_baseline_models  |  configs {CONFIGS}  |  models {list(MODELS)}  |  elf_common v{C.VERSION}")
rows, store = [], {}
for name in CONFIGS:
    d = C.make_dataset(name)
    X, y = d["X"], d["Y"]["active"]
    preds = refs_oof(d, X, name)
    for mname, fp in MODELS.items():
        r = C.run_protocol(fp, X, y, name, N_FOLDS, label=f"[{name}] {mname}")
        preds["oof"][mname], preds["final"][mname] = r["oof"], r["final"]
    for split, key in (("dev_oof", "oof"), ("final", "final")):
        P = pd.DataFrame(preds[key]).dropna()
        P["actual"] = y.loc[P.index]
        P.to_csv(OUT / f"predictions_{name}_{split}.csv")
        store[(name, split)] = P
        for col in [c for c in P.columns if c != "actual"]:
            m = C.metrics(P["actual"], P[col])
            rows.append({"config": name, "split": split, "model": col, "rows": len(P), **m})
            if col in MODELS:
                C.log_result(__file__, name, col, split, P["actual"], P[col], notes="fixed settings, no tuning, no weather")

    T = pd.DataFrame([r for r in rows if r["config"] == name])
    piv = T.pivot(index="model", columns="split", values="RMSE")[["dev_oof", "final"]]
    for ref in ("persistence", "ols_blend"):
        piv[f"skill_vs_{ref}_final"] = 1 - piv["final"] / piv.loc[ref, "final"]
    say(f"\n[{name}]  RMSE (kW); dev_oof rows {len(store[(name, 'dev_oof')]):,} | final rows {len(store[(name, 'final')]):,}")
    say(piv.sort_values("dev_oof").round(4).to_string())
    P = store[(name, "final")]
    for mname in MODELS:
        bt = C.block_bootstrap(P["actual"], P[mname], P["ols_blend"], block=d["cfg"]["spd"], n_boot=N_BOOT)
        say(f"   {mname} vs ols_blend (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)

# ---------------------------------------------------------------- plots
order = ["persistence", "ols_blend", "ridge", GBM_NAME]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for a, split in zip(ax, ("dev_oof", "final")):
    w = 0.8 / len(order)
    for i, mname in enumerate(order):
        v = [scores[(scores.config == c) & (scores.split == split) & (scores.model == mname)]["RMSE"].iloc[0] for c in CONFIGS]
        a.bar(np.arange(len(CONFIGS)) + i * w, v, width=w, label=mname)
    a.set_xticks(np.arange(len(CONFIGS)) + w * (len(order) - 1) / 2); a.set_xticklabels(CONFIGS)
    a.set_title(split); a.set_ylabel("RMSE (kW)")
ax[1].legend(fontsize=8)
fig.suptitle("Baseline models vs simple rules (lower is better)")
finish(fig, "01_rmse.png")

fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5 * len(CONFIGS), 4), sharey=True)
for a, name in zip(np.atleast_1d(ax), CONFIGS):
    P = store[(name, "final")]
    th = (P.index + np.timedelta64(int(C.cfg(name)["lead_min"]), "m")).hour
    for mname in order:
        e = ((P[mname] - P["actual"]) ** 2).groupby(th).mean() ** 0.5
        a.plot(e.index, e.values, marker=".", label=mname)
    a.set_title(name); a.set_xlabel("hour of the target bin"); a.set_xticks(range(0, 24, 3))
np.atleast_1d(ax)[0].set_ylabel("RMSE (kW)"); np.atleast_1d(ax)[-1].legend(fontsize=8)
fig.suptitle("RMSE by hour of day, final test")
finish(fig, "02_rmse_by_hour.png")

P = store[(CONFIGS[0], "final")].loc["2010-03-03 05:00":"2010-03-04 01:00"]
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(P.index, P["actual"], color="#222", lw=1.6, label="actual")
for mname in order:
    ax.plot(P.index, P[mname], lw=1, alpha=0.9, label=mname)
ax.set_ylabel("kW"); ax.set_title(f"{CONFIGS[0]}: one day of the final test (3 March 2010)"); ax.legend(fontsize=8)
finish(fig, "03_example_day.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}: scores.csv, predictions_*.csv, report.txt, 3 plots  |  leaderboard updated")
