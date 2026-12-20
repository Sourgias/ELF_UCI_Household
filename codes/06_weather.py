r"""
06_weather.py  -  does the weather help to forecast ONE household?   (2026-12-01)
================================================================================
Save as:  ELF_UCI_Household\codes\06_weather.py      Run: Spyder, F5.  About 10-15 minutes. Needs 01 (elf_common >= 1.2).

QUESTION: the two baseline models of 05 (ridge, gbm), with and without weather, on IDENTICAL rows.
The comparison is declared BEFORE looking at the final test: decided on dev_oof, confirmed on final.

VARIANTS (all causal: the value of an hour is used only from that hour on = what is known at prediction time):
    none     feature set v1 (as in 05)
    wx       + 5 observed weather variables: temperature, apparent temperature, wind speed, humidity, rain
    wx_plus  + heating degrees max(18 - T, 0) and the mean temperature of the last 24 h (slow weather signals)
Observed weather, not a forecast: for 15 / 60 min ahead the weather of the next hour is practically the current one.

ANALYSES:
    * RMSE / MAE per variant, dev_oof and final
    * paired day-block bootstrap: variant vs none (% RMSE change, 95% CI), dev_oof and final
    * where does it help? RMSE change by month of the year (dev_oof covers 3 years) and by hour of day
    * how much does the gbm use the weather? share of the total gain importance (LightGBM only)

Outputs (results\06_weather\): scores.csv, bootstrap.csv, by_month.csv, importance.csv, report.txt,
    01_change.png, 02_by_month.png, 03_by_hour.png, 04_importance.png  (+ leaderboard rows)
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
VARIANTS = ["none", "wx", "wx_plus"]
HDD_BASE = 18.0                  # °C, base of the heating degrees
N_FOLDS = 4
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.2", "elf_common.py v1.2 or newer is needed"
OUT = C.out_dir(__file__)
log = io.StringIO()
GBM = C.gbm_name()
MODELS = {"ridge": C.model_fp("ridge"), GBM: C.model_fp("gbm")}


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


def variant_tables(name):
    """X for every variant on the SAME rows (rows where the weather exists), y, cfg."""
    d0 = C.make_dataset(name, verbose=False)
    dw = C.make_dataset(name, weather=True)
    idx = d0["X"].index.intersection(dw["X"].index)
    c = dw["cfg"]
    wx_cols = dw["groups"]["weather"]
    b = C.load_table(C.P.PREPARED_DIR / f"bins_{c['res']}min")
    temp = C.build_weather(b.index, c["res"])["wx_temperature_2m"]
    plus = pd.DataFrame({"wx_hdd": (HDD_BASE - temp).clip(lower=0),
                         "wx_temp_mean_24h": temp.rolling(c["spd"], min_periods=int(0.9 * c["spd"])).mean()}, index=b.index)
    plus = plus.reindex(idx)
    ok = plus.notna().all(axis=1)
    idx = idx[ok.values]
    Xs = {"none": d0["X"].loc[idx],
          "wx": dw["X"].loc[idx],
          "wx_plus": pd.concat([dw["X"].loc[idx], plus.loc[idx]], axis=1)}
    say(f"[{name}] identical rows for all variants: {len(idx):,} (of {len(d0['X']):,}) | weather columns {wx_cols} + {list(plus.columns)}")
    return {v: Xs[v] for v in VARIANTS}, d0["Y"]["active"].loc[idx], c


C.banner(f"06_weather  |  configs {CONFIGS}  |  variants {VARIANTS}  |  models {list(MODELS)}  |  elf_common v{C.VERSION}")
rows, brows, mrows, irows, store = [], [], [], [], {}
for name in CONFIGS:
    Xs, y, c = variant_tables(name)
    P = {"oof": {}, "final": {}}
    for mname, fp in MODELS.items():
        for v in VARIANTS:
            r = C.run_protocol(fp, Xs[v], y, name, N_FOLDS, label=f"[{name}] {mname}/{v}", verbose=False)
            P["oof"][(mname, v)], P["final"][(mname, v)] = r["oof"], r["final"]
            print(f"   [{name}] {mname:6s} {v:8s} done in {r['seconds']:.0f} s")
    for split, key in (("dev_oof", "oof"), ("final", "final")):
        D = pd.DataFrame(P[key]).dropna()
        yy = y.loc[D.index]
        store[(name, split)] = (D, yy)
        for (mname, v) in D.columns:
            m = C.metrics(yy, D[(mname, v)])
            rows.append({"config": name, "split": split, "model": mname, "variant": v, "rows": len(D), **m})
            C.log_result(__file__, name, f"{mname}_{v}", split, yy, D[(mname, v)], notes=f"weather variant {v}")
            if v != "none":
                bt = C.block_bootstrap(yy, D[(mname, v)], D[(mname, "none")], block=c["spd"], n_boot=N_BOOT)
                brows.append({"config": name, "split": split, "model": mname, "variant": v, **bt})
    # by month (dev_oof: 3 years of out-of-fold predictions)
    D, yy = store[(name, "dev_oof")]
    tm = (D.index + np.timedelta64(int(c["lead_min"]), "m")).month
    for mname in MODELS:
        for v in VARIANTS[1:]:
            e0 = ((D[(mname, "none")] - yy) ** 2).groupby(tm).mean() ** 0.5
            e1 = ((D[(mname, v)] - yy) ** 2).groupby(tm).mean() ** 0.5
            for mo in e0.index:
                mrows.append({"config": name, "model": mname, "variant": v, "month": mo, "change_pct": 100 * (e1[mo] / e0[mo] - 1)})
    # gain importance of the weather columns (gbm fitted on all development rows, LightGBM only)
    if GBM == "lgbm":
        import lightgbm as lgb
        dev, _ = C.split_dev_final(y.index, name)
        for v in VARIANTS[1:]:
            m = lgb.LGBMRegressor(**C.GBM_PARAMS, random_state=C.RANDOM_STATE, n_jobs=-1, verbose=-1, importance_type="gain")
            m.fit(Xs[v][dev], y[dev])
            imp = pd.Series(m.feature_importances_, index=Xs[v].columns)
            imp = imp / imp.sum()
            wxs = imp[imp.index.str.startswith("wx_")].sort_values(ascending=False)
            irows.append({"config": name, "variant": v, "weather_gain_share_pct": 100 * wxs.sum(),
                          **{f"imp_{k}": round(100 * val, 3) for k, val in wxs.items()}})

    S = pd.DataFrame([r for r in rows if r["config"] == name])
    say(f"\n[{name}] RMSE (kW)")
    say(S.pivot_table(index=["model", "variant"], columns="split", values="RMSE")[["dev_oof", "final"]].round(4).to_string())
    B = pd.DataFrame([r for r in brows if r["config"] == name])
    say("   RMSE change vs 'none' (%, day-block bootstrap 95% CI; negative = weather helps):")
    for _, r in B.iterrows():
        sig = "yes" if (r.ci_high < 0 or r.ci_low > 0) else "no"
        say(f"     {r.model:6s} {r.variant:8s} {r.split:8s} {r.change_pct:+6.2f}%  [{r.ci_low:+.2f}, {r.ci_high:+.2f}]  CI excludes 0: {sig}")

scores, boot, bymon = pd.DataFrame(rows), pd.DataFrame(brows), pd.DataFrame(mrows)
scores.to_csv(OUT / "scores.csv", index=False)
boot.to_csv(OUT / "bootstrap.csv", index=False)
bymon.to_csv(OUT / "by_month.csv", index=False)
if irows:
    imp = pd.DataFrame(irows)
    imp.to_csv(OUT / "importance.csv", index=False)
    say("\nWeather share of the total gain importance of the gbm (%):")
    say(imp[["config", "variant", "weather_gain_share_pct"]].round(2).to_string(index=False))

# ---------------------------------------------------------------- plots
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
labels = [f"{m}/{v}" for m in MODELS for v in VARIANTS[1:]]
for a, split in zip(ax, ("dev_oof", "final")):
    w = 0.8 / len(labels)
    for i, (m, v) in enumerate([(m, v) for m in MODELS for v in VARIANTS[1:]]):
        sub = boot[(boot.split == split) & (boot.model == m) & (boot.variant == v)].set_index("config").loc[CONFIGS]
        x = np.arange(len(CONFIGS)) + i * w
        a.bar(x, sub["change_pct"], width=w, label=f"{m}/{v}")
        a.errorbar(x, sub["change_pct"], yerr=[sub["change_pct"] - sub["ci_low"], sub["ci_high"] - sub["change_pct"]],
                   fmt="none", ecolor="#222", capsize=3, lw=1)
    a.axhline(0, color="#999", lw=0.8)
    a.set_xticks(np.arange(len(CONFIGS)) + w * (len(labels) - 1) / 2); a.set_xticklabels(CONFIGS)
    a.set_title(split); a.set_ylabel("RMSE change vs no weather (%)")
ax[1].legend(fontsize=8)
fig.suptitle("Effect of weather (negative = better), with 95% CI")
finish(fig, "01_change.png")

fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5 * len(CONFIGS), 4), sharey=True)
for a, name in zip(np.atleast_1d(ax), CONFIGS):
    for m in MODELS:
        s = bymon[(bymon.config == name) & (bymon.model == m) & (bymon.variant == "wx")]
        a.plot(s["month"], s["change_pct"], marker="o", label=f"{m}/wx")
    a.axhline(0, color="#999", lw=0.8); a.set_xticks(range(1, 13)); a.set_xlabel("month"); a.set_title(name)
np.atleast_1d(ax)[0].set_ylabel("RMSE change vs no weather (%)"); np.atleast_1d(ax)[-1].legend(fontsize=8)
fig.suptitle("Where in the year does the weather help? (dev_oof)")
finish(fig, "02_by_month.png")

fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5 * len(CONFIGS), 4), sharey=True)
for a, name in zip(np.atleast_1d(ax), CONFIGS):
    D, yy = store[(name, "dev_oof")]
    th = (D.index + np.timedelta64(int(C.cfg(name)["lead_min"]), "m")).hour
    for m in MODELS:
        e0 = ((D[(m, "none")] - yy) ** 2).groupby(th).mean() ** 0.5
        e1 = ((D[(m, "wx")] - yy) ** 2).groupby(th).mean() ** 0.5
        a.plot(e0.index, 100 * (e1 / e0 - 1), marker=".", label=f"{m}/wx")
    a.axhline(0, color="#999", lw=0.8); a.set_xticks(range(0, 24, 3)); a.set_xlabel("hour of the target bin"); a.set_title(name)
np.atleast_1d(ax)[0].set_ylabel("RMSE change vs no weather (%)"); np.atleast_1d(ax)[-1].legend(fontsize=8)
fig.suptitle("At which hours does the weather help? (dev_oof)")
finish(fig, "03_by_hour.png")

if irows:
    fig, ax = plt.subplots(figsize=(8, 4))
    s = imp[imp.variant == "wx_plus"].set_index("config")
    cols = [c for c in s.columns if c.startswith("imp_")]
    s[cols].loc[[c for c in CONFIGS if c in s.index]].plot.bar(stacked=True, ax=ax)
    ax.set_ylabel("% of the total gain importance"); ax.set_title(f"How much the {GBM} uses each weather variable (wx_plus)")
    ax.legend([c.replace("imp_wx_", "") for c in cols], fontsize=7)
    finish(fig, "04_importance.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
