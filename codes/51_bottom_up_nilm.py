r"""
51_bottom_up_nilm.py  -  bottom-up forecasting for a house WITHOUT sub-meters, with NILM as "virtual sub-meters"   (2026-12-16)
===============================================================================================================================
Save as:  ELF_UCI_Household\codes\51_bottom_up_nilm.py      Run: Spyder F5 or PowerShell.  About 45-75 min (3 configs).
Needs 01 (elf_common >= 1.4).

QUESTION: bottom-up (30/31) was the best idea of the project, but it needs sub-meters, which almost no house has.
Can NILM estimates of the parts replace the real sub-meters, and how much of the bottom-up gain survives?

SCENARIO (no leakage, realistic): sub-meters are installed for ONE calibration year (2007), the NILM model of 50
(realtime, LightGBM per part, parts scaled to add up to the measured total) is trained on that year, then the
sub-meters are removed. From 2008 on, only the main meter exists; the NILM model (never refitted) estimates the parts.
All forecasting models below are trained and scored on rows from 2008 on (dev_oof: 4 forward folds; final: Feb-Oct 2010).

MODELS (LightGBM, fixed settings of 05), all on the SAME rows:
    direct_agg      main-meter features only -> total.                              fair baseline for a normal house
    direct_agg_nf   main-meter features + NILM part history -> total                NILM parts as extra features
    bu_nilm         main-meter features + NILM part history -> each NILM part at t+H, then sum      THE NEW IDEA
    mean_nilm       (direct_agg_nf + bu_nilm) / 2
    direct_full     all features incl. real sub-meters -> total                      (= direct_05 on these rows)
    bu_true         all features incl. real sub-meters -> each real part, then sum   (= bottom-up of 30) ceiling
"gap recovered" = (direct_agg - X) / (direct_agg - bu_true): the share of the sub-meter benefit that X keeps.

Outputs (results\51_bottom_up_nilm\): scores.csv, nilm_quality.csv, predictions_<config>_<split>.csv, report.txt,
    01_rmse.png  (+ leaderboard rows)
"""
import io
import os
import sys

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
CALIB_END = pd.Timestamp("2008-01-01")      # sub-meters exist before this date only (NILM training)
REFERENCES = True                           # also direct_full and bu_true (the real sub-meters) on the same rows
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed (sub3 standby fix)"
OUT = C.out_dir(__file__)
log = io.StringIO()
PARTS = ["sub1", "sub2", "sub3", "unmet"]
AGG = ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity"]
SUBWORDS = ("Sub", "Unmetered")             # a column with one of these in its name uses the real sub-meters
COLORS = {"direct_agg": "#9aa8b8", "direct_agg_nf": "#e0a040", "bu_nilm": "#b85f12", "mean_nilm": "#7f77dd",
          "direct_full": "#d9d9d9", "bu_true": "#1e7f6a"}


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


def h2s(h, res):
    return max(int(round(h * 60 / res)), 1)


# ------------------------------------------------------------------------------------------------ NILM (as 50, realtime)
def nilm_features(b, res):
    stats = [f"{s}_{st}" for s in AGG for st in C.STATS if f"{s}_{st}" in b.columns]
    X = b[stats].copy()
    t = b.index
    mod = t.hour * 60 + t.minute
    X["Time_sin"], X["Time_cos"] = np.sin(2 * np.pi * mod / 1440.0), np.cos(2 * np.pi * mod / 1440.0)
    X["DayOfWeek_sin"], X["DayOfWeek_cos"] = np.sin(2 * np.pi * t.dayofweek / 7.0), np.cos(2 * np.pi * t.dayofweek / 7.0)
    X["DayOfYear_sin"], X["DayOfYear_cos"] = np.sin(2 * np.pi * t.dayofyear / 365.25), np.cos(2 * np.pi * t.dayofyear / 365.25)
    X["Is_Weekend"] = (t.dayofweek >= 5).astype(int)
    X["Apparent_kVA"] = np.sqrt(b["Global_active_power_mean"] ** 2 + b["Global_reactive_power_mean"] ** 2)
    X["Power_factor"] = (b["Global_active_power_mean"] / X["Apparent_kVA"].replace(0, np.nan)).fillna(1.0)
    hist = {}
    for col in ["Global_active_power_mean", "Global_active_power_max", "Global_active_power_std",
                "Global_reactive_power_mean", "Voltage_mean"]:
        for h in C.LAG_HOURS:
            if h * 60 >= res:
                hist[f"{col}_lag_{h:g}h"] = b[col].shift(h2s(h, res))
        for h in C.ROLL_HOURS:
            w = max(h2s(h, res), 2)
            r = b[col].shift(1).rolling(w, min_periods=w)
            hist[f"{col}_roll_mean_{h:g}h"], hist[f"{col}_roll_std_{h:g}h"] = r.mean(), r.std()
    return pd.concat([X, pd.DataFrame(hist, index=b.index)], axis=1)


def nilm_estimates(res):
    """Train NILM on the calibration year, estimate the parts (kW) of EVERY bin. Returns (est, true parts, total)."""
    b = C.load_table(C.bins_stem(res))
    hours = res / 60.0
    F = nilm_features(b, res)
    T = pd.DataFrame({"sub1": b["Sub1_energy_kWh"] / hours, "sub2": b["Sub2_energy_kWh"] / hours,
                      "sub3": b["Sub3_energy_kWh"] / hours}, index=b.index)
    total = b["Global_active_power_mean"]
    T["unmet"] = (total - T[["sub1", "sub2", "sub3"]].sum(axis=1)).clip(lower=0)
    ok = F.notna().all(axis=1) & total.notna()
    cal = ok & T.notna().all(axis=1) & (b.index < CALIB_END)
    fp = C.model_fp("gbm")
    raw = pd.DataFrame({p: fp(F[cal], T.loc[cal, p], F[ok]) for p in PARTS}, index=F.index[ok]).clip(lower=0)
    s = raw.sum(axis=1).replace(0, np.nan)
    est = raw.div(s, axis=0).mul(total[ok], axis=0)
    est = est.fillna(pd.DataFrame({p: total[ok] / 4 for p in PARTS}))
    return est.reindex(b.index), T, total, int(cal.sum())


def part_history(est, res):
    """NILM part estimates -> forecasting features: value now, lags, rolling mean/std (all causal)."""
    out = {}
    for p in PARTS:
        s = est[p]
        out[f"nilm_{p}_now"] = s
        for h in C.LAG_HOURS:
            if h * 60 >= res:
                out[f"nilm_{p}_lag_{h:g}h"] = s.shift(h2s(h, res))
        for h in C.ROLL_HOURS:
            w = max(h2s(h, res), 2)
            r = s.shift(1).rolling(w, min_periods=w)
            out[f"nilm_{p}_roll_mean_{h:g}h"], out[f"nilm_{p}_roll_std_{h:g}h"] = r.mean(), r.std()
    return pd.DataFrame(out, index=est.index)


# ------------------------------------------------------------------------------------------------ main
C.banner(f"51_bottom_up_nilm  |  configs {CONFIGS}  |  NILM trained on bins before {CALIB_END.date()} only  |  "
         f"model {C.gbm_name()}  |  elf_common v{C.VERSION}")
fp = C.model_fp("gbm")
rows, qual, nilm_cache = [], [], {}
for name in CONFIGS:
    d = C.make_dataset(name)
    c = d["cfg"]
    res, H, hours = c["res"], c["horizon"], c["hours"]
    if res not in nilm_cache:
        nilm_cache[res] = nilm_estimates(res)
        est, T, total, n_cal = nilm_cache[res]
        for period, m in [("dev after calibration", (est.index >= CALIB_END) & (est.index < C.FINAL_TEST_START)),
                          ("final test", est.index >= C.FINAL_TEST_START)]:
            ok = m & est.notna().all(axis=1) & T.notna().all(axis=1)
            r2 = {p: C.metrics(T.loc[ok, p], est.loc[ok, p])["R2"] for p in PARTS}
            qual.append({"res": res, "period": period, **{f"R2_{p}": v for p, v in r2.items()}})
            say(f"[NILM {res} min] trained on {n_cal:,} bins of 2007 | quality on {period}: "
                + ", ".join(f"{p} R2 {v:.2f}" for p, v in r2.items()))
    est, T, total, _ = nilm_cache[res]

    X_full = d["X"]
    X_agg = X_full[[col for col in X_full.columns if not any(w in col for w in SUBWORDS)]]
    NF = part_history(est, res).reindex(X_full.index)
    est_target = est.shift(-H).reindex(X_full.index)           # NILM parts of the target bin (labels for bu_nilm)
    keep = (X_full.index >= CALIB_END) & NF.notna().all(axis=1) & est_target.notna().all(axis=1)
    X_full, X_agg, NF, est_target = X_full[keep], X_agg[keep], NF[keep], est_target[keep]
    Y = d["Y"][keep]
    X_nf = pd.concat([X_agg, NF], axis=1)
    true_parts = pd.DataFrame({"sub1": Y["sub1"] / hours, "sub2": Y["sub2"] / hours, "sub3": Y["sub3"] / hours,
                               "unmet": Y["unmet"]})
    say(f"\n[{name}] rows from {CALIB_END.date()} on: {len(Y):,} | features: main meter {X_agg.shape[1]}, "
        f"+ NILM history {NF.shape[1]}, all (real sub-meters) {X_full.shape[1]}")

    R = {}
    R["direct_agg"] = C.run_protocol(fp, X_agg, Y["active"], name, label=f"[{name}] direct_agg")
    R["direct_agg_nf"] = C.run_protocol(fp, X_nf, Y["active"], name, label=f"[{name}] direct_agg_nf")
    parts = {p: C.run_protocol(fp, X_nf, est_target[p], name, label=f"[{name}] bu_nilm {p}") for p in PARTS}
    R["bu_nilm"] = {s: sum(parts[p][s] for p in PARTS) for s in ("oof", "final")}
    R["mean_nilm"] = {s: (R["direct_agg_nf"][s] + R["bu_nilm"][s]) / 2 for s in ("oof", "final")}
    if REFERENCES:
        R["direct_full"] = C.run_protocol(fp, X_full, Y["active"], name, label=f"[{name}] direct_full")
        tp = {p: C.run_protocol(fp, X_full, true_parts[p], name, label=f"[{name}] bu_true {p}") for p in PARTS}
        R["bu_true"] = {s: sum(tp[p][s] for p in PARTS) for s in ("oof", "final")}

    store = {}
    for split, key in (("dev_oof", "oof"), ("final", "final")):
        D = pd.DataFrame({m: R[m][key] for m in R}).dropna()
        yy = Y["active"].loc[D.index]
        D.assign(actual=yy).to_csv(OUT / f"predictions_{name}_{split}.csv")
        store[split] = (D, yy)
        for m in D.columns:
            rows.append({"config": name, "split": split, "model": m, "rows": len(D), **C.metrics(yy, D[m])})
            C.log_result(__file__, name, m, split, yy, D[m], notes=f"NILM trained before {CALIB_END.date()}; rows from then on")

    T_ = pd.DataFrame([r for r in rows if r["config"] == name]).pivot(index="model", columns="split", values="RMSE")
    say(f"[{name}] RMSE (kW)\n" + T_[["dev_oof", "final"]].sort_values("dev_oof").round(4).to_string())
    D, yy = store["final"]
    rm = {m: C.metrics(yy, D[m])["RMSE"] for m in D.columns}
    nilm_models = ["direct_agg_nf", "bu_nilm", "mean_nilm"]
    Dd, yd = store["dev_oof"]
    best = min(nilm_models, key=lambda m: C.metrics(yd, Dd[m])["RMSE"])
    say(f"   best NILM model on dev_oof: {best}")
    pairs = [("bu_nilm", "direct_agg"), (best, "direct_agg"), ("direct_agg_nf", "direct_agg")]
    if REFERENCES:
        pairs += [(best, "bu_true"), ("bu_true", "direct_agg")]
    for a, b_ in dict.fromkeys(pairs):
        bt = C.block_bootstrap(yy, D[a], D[b_], block=c["spd"], n_boot=N_BOOT)
        say(f"   {a} vs {b_} (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")
    if REFERENCES and rm["direct_agg"] > rm["bu_true"]:
        for m in nilm_models:
            g = (rm["direct_agg"] - rm[m]) / (rm["direct_agg"] - rm["bu_true"])
            say(f"   gap recovered by {m}: {100 * g:.0f}% of the benefit of real sub-meters")

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)
pd.DataFrame(qual).to_csv(OUT / "nilm_quality.csv", index=False)

fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5.5 * len(CONFIGS), 4.2), squeeze=False)
for a, name in zip(ax[0], CONFIGS):
    s = scores[(scores.config == name) & (scores.split == "final")].sort_values("RMSE", ascending=False)
    a.barh(s.model, s.RMSE, color=[COLORS.get(m, "#999999") for m in s.model])
    a.set_xlim(s.RMSE.min() * 0.95, s.RMSE.max() * 1.01); a.set_title(f"{name} - final test"); a.set_xlabel("RMSE (kW)")
fig.suptitle("A house without sub-meters: main meter only (grey), with NILM (orange/purple), real sub-meters (green)")
finish(fig, "01_rmse.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
