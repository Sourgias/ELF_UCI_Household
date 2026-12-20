r"""
36_train_window.py  -  does the model learn better from RECENT data only, or with recent data weighted more?   (2026-12-16)
======================================================================================================================
Save as:  ELF_UCI_Household\codes\36_train_window.py      Run: Spyder F5 or PowerShell (python -u).  About 25-45 min.
Needs 01 (elf_common >= 1.4).

QUESTION: the house changes over the years (e.g. the sub3 standby from 2008 on). Every script so far trains on ALL the
development data (Jan 2007 on). Is it better to forget the old data, or to give it less weight?

VARIANTS (same LightGBM settings as 05, same rows to forecast, same folds; only the TRAINING rows / weights change):
    all        every training row (as in 05)                                        reference
    last_2y    only the last 2 years before the end of the training period
    last_1y    only the last year
    last_6m    only the last 6 months
    w_hl2y     every row, weight 0.5 ** (age / 2 years)    (a row 2 years old counts half)
    w_hl1y     every row, weight 0.5 ** (age / 1 year)
"age" = time from the row to the END of its training period, so each fold and the final fit use their own window.
(In the first folds the training period is shorter than some windows: then the window is simply all of it.)

TARGETS: direct (total) for every config in CONFIGS; bottom-up (4 part models, summed) for BU_CONFIGS.
SCORES: dev_oof and final RMSE, best variant chosen on dev_oof, bootstrap of every variant vs 'all' on the final test.

Outputs (results\36_train_window\): scores.csv, predictions_<config>_<target>_<split>.csv, report.txt, 01_rmse.png
    (+ leaderboard rows)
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
CONFIGS = ["60x1", "15x1", "15x4"]
BU_CONFIGS = ["15x1"]                       # also bottom-up for these (5 models per fit -> slower)
WINDOWS = {"last_2y": 730, "last_1y": 365, "last_6m": 182}          # days
HALF_LIVES = {"w_hl2y": 730, "w_hl1y": 365}                          # days
N_BOOT = 1000
SHOW_PLOTS = False                          # False: no window to close when run from PowerShell
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed (sub3 standby fix)"
OUT = C.out_dir(__file__)
log = io.StringIO()
VARIANTS = ["all"] + list(WINDOWS) + list(HALF_LIVES)
PARTS = ["sub1", "sub2", "sub3", "unmet"]
COLORS = {"all": "#3a6fb0", "last_2y": "#e0a040", "last_1y": "#b85f12", "last_6m": "#7a3d0a",
          "w_hl2y": "#1e7f6a", "w_hl1y": "#0f4f40"}


def say(*a):
    print(*a, flush=True)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


def make_est():
    g = C.GBM_PARAMS
    if C.gbm_name() == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(**g, random_state=C.RANDOM_STATE, n_jobs=-1, verbose=-1)
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=g["n_estimators"], learning_rate=g["learning_rate"],
                                         max_leaf_nodes=g["num_leaves"], min_samples_leaf=g["min_child_samples"],
                                         l2_regularization=g["reg_lambda"], early_stopping=False, random_state=C.RANDOM_STATE)


def rows_and_weights(index_tr, variant):
    """Training rows kept and their weights for a variant; age measured to the end of this training period."""
    age = (index_tr.max() - index_tr) / pd.Timedelta(days=1)
    age = np.asarray(age, float)
    if variant == "all":
        return np.ones(len(index_tr), bool), None
    if variant in WINDOWS:
        keep = age <= WINDOWS[variant]
        return keep, None
    return np.ones(len(index_tr), bool), 0.5 ** (age / HALF_LIVES[variant])


def fit_predict(X, y, tr, te, variant):
    keep, w = rows_and_weights(X.index[tr], variant)
    est = make_est()
    Xa, ya = X.iloc[tr][keep], y.iloc[tr][keep]
    if w is None:
        est.fit(Xa, ya)
    else:
        est.fit(Xa, ya, sample_weight=w[keep])
    return pd.Series(est.predict(X.iloc[te]), index=X.index[te]), int(keep.sum())


# ------------------------------------------------------------------------------------------------ main
C.banner(f"36_train_window  |  configs {CONFIGS} (bottom-up also for {BU_CONFIGS})  |  variants {VARIANTS}  |  "
         f"model {C.gbm_name()}  |  elf_common v{C.VERSION}")
rows = []
for name in CONFIGS:
    d = C.make_dataset(name)
    X, Y, c = d["X"], d["Y"], d["cfg"]
    h = c["hours"]
    parts = {"sub1": Y["sub1"] / h, "sub2": Y["sub2"] / h, "sub3": Y["sub3"] / h, "unmet": Y["unmet"]}
    dev, fin = C.split_dev_final(X.index, name)
    dev_pos = np.where(dev)[0]
    splits = [("dev_oof", dev_pos[tr], dev_pos[te]) for tr, te in C.time_folds(len(dev_pos), name)] + \
             [("final", dev_pos, np.where(fin)[0])]
    targets = ["direct"] + (["bottom_up"] if name in BU_CONFIGS else [])
    for target in targets:
        P = {s_: {v: [] for v in VARIANTS} for s_ in ("dev_oof", "final")}
        t0 = time.time()
        for split, tr, te in splits:
            for v in VARIANTS:
                if target == "direct":
                    p, n = fit_predict(X, Y["active"], tr, te, v)
                else:
                    outs = [fit_predict(X, parts[q], tr, te, v) for q in PARTS]
                    p, n = sum(o[0] for o in outs), outs[0][1]
                P[split][v].append(p)
                if split == "final":
                    say(f"   [{name} {target}] final fit {v:8s}: {n:,} training rows")
        print(f"   [{name} {target}] done in {time.time() - t0:.0f} s", flush=True)
        for split in P:
            D = pd.DataFrame({v: pd.concat(P[split][v]) for v in VARIANTS}).dropna()
            yy = Y["active"].loc[D.index]
            D.assign(actual=yy).to_csv(OUT / f"predictions_{name}_{target}_{split}.csv")
            for v in VARIANTS:
                rows.append({"config": name, "target": target, "split": split, "variant": v, **C.metrics(yy, D[v])})
                if split == "final":
                    C.log_result(__file__, name, f"{target}_{v}", split, yy, D[v], notes="training window / recency weights")
            if split == "final":
                FIN, YF = D, yy
        T = pd.DataFrame([r for r in rows if r["config"] == name and r["target"] == target])
        T = T.pivot(index="variant", columns="split", values="RMSE")[["dev_oof", "final"]].loc[VARIANTS]
        best = T["dev_oof"].idxmin()
        say(f"\n[{name} {target}] RMSE (kW) | best on dev_oof: {best}\n" + T.round(4).to_string())
        for v in VARIANTS[1:]:
            bt = C.block_bootstrap(YF, FIN[v], FIN["all"], block=c["spd"], n_boot=N_BOOT)
            say(f"   {v:8s} vs all (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)

groups = scores[["config", "target"]].drop_duplicates().values.tolist()
fig, ax = plt.subplots(1, len(groups), figsize=(4.5 * len(groups), 4), squeeze=False)
for a, (name, target) in zip(ax[0], groups):
    s = scores[(scores.config == name) & (scores.target == target) & (scores.split == "final")].set_index("variant").loc[VARIANTS]
    a.bar(range(len(VARIANTS)), s.RMSE, color=[COLORS[v] for v in VARIANTS])
    a.set_xticks(range(len(VARIANTS))); a.set_xticklabels(VARIANTS, rotation=45, ha="right", fontsize=8)
    a.set_ylim(s.RMSE.min() * 0.97, s.RMSE.max() * 1.02); a.set_title(f"{name} {target}"); a.set_ylabel("RMSE (kW)")
fig.suptitle("Training on all data (blue), recent data only (orange/brown), recent data weighted more (green) - final test")
finish(fig, "01_rmse.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated", flush=True)
