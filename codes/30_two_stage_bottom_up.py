r"""
30_two_stage_bottom_up.py  -  use the structure of the load: forecast its parts, then add them up or feed them on   (2026-12-08)
=============================================================================================================================
Save as:  ELF_UCI_Household\codes\30_two_stage_bottom_up.py      Run: Spyder, F5.  About 10-20 min. Needs 01, 05, 10 (elf_common >= 1.2).

IDEA: total load = sub1 (kitchen) + sub2 (laundry) + sub3 (water heater / AC) + unmetered (everything else).
Each part has its own logic (the water heater follows a thermostat, the kitchen follows meals...). Instead of one model for
the total ("direct"), forecast the parts and use them:
    bottom_up        total = sub1 + sub2 + sub3 + unmet        (no extra model; parts clipped at 0 in bottom_up_clip0)
    two_stage        a 2nd LightGBM gets the normal features + the 4 part forecasts and predicts the total

STAGE 1 (the parts): one LightGBM per part, settings of 05 (elf_common.model_fp('gbm')), feature set v1, no weather.
    Development forecasts are OUT-OF-FOLD (forward folds): each value comes from a model trained only on earlier data.
STAGE 2 (two_stage): trained ONLY on rows that have out-of-fold stage-1 forecasts, again with forward folds -> no leakage.
    Final test: stage-1 models refitted on all development rows predict the test; stage 2 (trained on the OOF rows) uses them.

COMPARED on identical rows (the dev_oof rows of the two-stage model, and the final test) with: direct LightGBM (05),
mean of the tuned 2D models (10), ols_blend. Day-block bootstrap: bottom_up and two_stage vs direct.

Outputs (results\30_two_stage_bottom_up\): scores.csv, components.csv (how predictable each part is), predictions_<config>_<split>.csv,
    report.txt, 01_rmse.png, 02_components.png, 03_by_hour.png  (+ leaderboard rows)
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
CONFIGS = ["60x1", "15x1", "15x4"]
N_FOLDS = 4
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.2", "elf_common.py v1.2 or newer is needed"
OUT = C.out_dir(__file__)
log = io.StringIO()
GBM = C.gbm_name()
FP = C.model_fp("gbm")
PARTS = {"sub1": "kitchen", "sub2": "laundry", "sub3": "water heater / AC", "unmet": "unmetered"}


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


def refs(name, split, index):
    s = "dev_oof" if split == "dev_oof" else "final"
    ref = pd.DataFrame(index=index)
    for f, cols in ((C.P.RESULTS_DIR / "05_baseline_models" / f"predictions_{name}_{s}.csv", {"ols_blend": "ols_blend", GBM: "direct_05"}),
                    (C.P.RESULTS_DIR / "10_tuning" / f"predictions_{name}_{s}.csv", {"mean_of_tuned": "best_2D_mean_of_tuned_10"})):
        if f.exists():
            b = pd.read_csv(f, index_col=0, parse_dates=True)
            have = {k: v for k, v in cols.items() if k in b.columns}
            ref = ref.join(b[list(have)].rename(columns=have))
    return ref


C.banner(f"30_two_stage_bottom_up  |  configs {CONFIGS}  |  model {GBM} (settings of 05)  |  elf_common v{C.VERSION}")
rows, comp_rows, store = [], [], {}
for name in CONFIGS:
    d = C.make_dataset(name)
    X, Y, c = d["X"], d["Y"], d["cfg"]
    h = c["hours"]
    Ykw = pd.DataFrame({"sub1": Y["sub1"] / h, "sub2": Y["sub2"] / h, "sub3": Y["sub3"] / h, "unmet": Y["unmet"]}, index=Y.index)
    # ---------------- stage 1: the four parts (OOF on dev + final)
    s1 = {"oof": {}, "final": {}}
    for part in PARTS:
        r = C.run_protocol(FP, X, Ykw[part], name, N_FOLDS, label=f"[{name}] stage 1 {part}", verbose=False)
        s1["oof"][part], s1["final"][part] = r["oof"], r["final"]
        print(f"   [{name}] stage 1 {part:5s} done in {r['seconds']:.0f} s")
    S1o, S1f = pd.DataFrame(s1["oof"]).dropna(), pd.DataFrame(s1["final"])
    for split, S1 in (("dev_oof", S1o), ("final", S1f)):
        for part in PARTS:
            m = C.metrics(Ykw.loc[S1.index, part], S1[part])
            comp_rows.append({"config": name, "split": split, "part": part, "mean_kw": Ykw.loc[S1.index, part].mean(), **m})
    # ---------------- bottom-up
    bu = {"oof": S1o.sum(axis=1), "final": S1f.sum(axis=1)}
    bu0 = {"oof": S1o.clip(lower=0).sum(axis=1), "final": S1f.clip(lower=0).sum(axis=1)}
    # ---------------- stage 2: normal features + the 4 OOF part forecasts, only on rows that have them
    feats = pd.concat([S1o, S1f]).add_prefix("s1_")
    X2 = X.loc[feats.index].join(feats)
    r2 = C.run_protocol(FP, X2, Y["active"].loc[X2.index], name, N_FOLDS, label=f"[{name}] stage 2", verbose=False)
    print(f"   [{name}] stage 2 done in {r2['seconds']:.0f} s")
    for split, key in (("dev_oof", "oof"), ("final", "final")):
        idx = r2[key].index
        D = pd.DataFrame({"two_stage": r2[key], "bottom_up": bu[key].loc[idx], "bottom_up_clip0": bu0[key].loc[idx]}, index=idx)
        D = D.join(refs(name, split, idx)).dropna()
        yy = Y["active"].loc[D.index]
        D.assign(actual=yy).join(S1o.add_prefix("part_") if split == "dev_oof" else S1f.add_prefix("part_")).to_csv(
            OUT / f"predictions_{name}_{split}.csv")
        store[(name, split)] = (D, yy)
        for col in D.columns:
            m = C.metrics(yy, D[col])
            rows.append({"config": name, "split": split, "model": col, "rows": len(D), **m})
            if col in ("two_stage", "bottom_up", "bottom_up_clip0"):
                C.log_result(__file__, name, col, split, yy, D[col], notes=f"parts forecast with {GBM} (05 settings), no weather")
    T = pd.DataFrame([r for r in rows if r["config"] == name])
    say(f"\n[{name}] RMSE (kW)   dev_oof rows {len(store[(name, 'dev_oof')][0]):,} (= two-stage OOF rows) | final {len(store[(name, 'final')][0]):,}")
    say(T.pivot(index="model", columns="split", values="RMSE")[["dev_oof", "final"]].sort_values("dev_oof").round(4).to_string())
    Cm = pd.DataFrame([r for r in comp_rows if r["config"] == name and r["split"] == "final"])
    say("   parts on the final test (kW):  " + " | ".join(f"{r.part} mean {r.mean_kw:.3f} RMSE {r.RMSE:.3f} R2 {r.R2:.2f}" for r in Cm.itertuples()))
    D, yy = store[(name, "final")]
    if "direct_05" in D.columns:
        for col in ("bottom_up", "bottom_up_clip0", "two_stage"):
            bt = C.block_bootstrap(yy, D[col], D["direct_05"], block=c["spd"], n_boot=N_BOOT)
            say(f"   {col:16s} vs direct_05 (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")
    if "best_2D_mean_of_tuned_10" in D.columns:
        bt = C.block_bootstrap(yy, D["two_stage"], D["best_2D_mean_of_tuned_10"], block=c["spd"], n_boot=N_BOOT)
        say(f"   two_stage        vs best_2D_mean_of_tuned_10 (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")

scores, comps = pd.DataFrame(rows), pd.DataFrame(comp_rows)
scores.to_csv(OUT / "scores.csv", index=False)
comps.to_csv(OUT / "components.csv", index=False)

# ---------------------------------------------------------------- plots
cfgs = [c for c in CONFIGS if (c, "final") in store]
order = [m for m in ["ols_blend", "direct_05", "best_2D_mean_of_tuned_10", "bottom_up", "bottom_up_clip0", "two_stage"] if m in set(scores.model)]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a, split in zip(ax, ("dev_oof", "final")):
    w = 0.8 / len(order)
    for i, mname in enumerate(order):
        v = [scores[(scores.config == cf) & (scores.split == split) & (scores.model == mname)]["RMSE"].min() for cf in cfgs]
        a.bar(np.arange(len(cfgs)) + i * w, v, width=w, label=mname)
    a.set_xticks(np.arange(len(cfgs)) + w * (len(order) - 1) / 2); a.set_xticklabels(cfgs)
    a.set_title(split); a.set_ylabel("RMSE (kW)")
    a.set_ylim(scores[scores.split == split]["RMSE"].min() * 0.85, None)
ax[1].legend(fontsize=7)
fig.suptitle("Direct vs bottom-up vs two-stage")
finish(fig, "01_rmse.png")

fig, ax = plt.subplots(1, len(cfgs), figsize=(5 * len(cfgs), 4), sharey=True)
for a, cf in zip(np.atleast_1d(ax), cfgs):
    s = comps[(comps.config == cf) & (comps.split == "final")].set_index("part").loc[list(PARTS)]
    a.bar([f"{p}\n{PARTS[p]}" for p in s.index], s["R2"], color=["#2a78d6", "#eb6834", "#1baf7a", "#8a8a8a"])
    a.set_title(f"{cf}: how predictable is each part?"); a.set_ylim(0, 1); a.tick_params(axis="x", labelsize=8)
np.atleast_1d(ax)[0].set_ylabel("R² on the final test")
finish(fig, "02_components.png")

fig, ax = plt.subplots(1, len(cfgs), figsize=(5 * len(cfgs), 4), sharey=True)
for a, cf in zip(np.atleast_1d(ax), cfgs):
    D, yy = store[(cf, "final")]
    th = (D.index + np.timedelta64(int(C.cfg(cf)["lead_min"]), "m")).hour
    for mname in [m for m in ("direct_05", "bottom_up", "two_stage") if m in D.columns]:
        e = ((D[mname] - yy) ** 2).groupby(th).mean() ** 0.5
        a.plot(e.index, e.values, marker=".", label=mname)
    a.set_title(cf); a.set_xlabel("hour of the target bin"); a.set_xticks(range(0, 24, 3))
np.atleast_1d(ax)[0].set_ylabel("RMSE (kW)"); np.atleast_1d(ax)[-1].legend(fontsize=8)
fig.suptitle("Where does the structure help? RMSE by hour, final test")
finish(fig, "03_by_hour.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
