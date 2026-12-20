r"""
50_nilm.py  -  NILM: which part of the house uses the power, seen ONLY from the main meter   (2026-12-16)
===========================================================================================================
Save as:  ELF_UCI_Household\codes\50_nilm.py      Run: Spyder, F5.  About 20-40 min (2 resolutions x 2 contexts).
Needs 01 (elf_common >= 1.4).

NILM (Non-Intrusive Load Monitoring) = disaggregation: from the MAIN METER alone, estimate how much each part of the
house uses. It is NOT forecasting: the question is about the SAME time interval, not the future.
    inputs : only what the main meter sees   -> active power, reactive power, voltage, intensity (stats inside the bin:
             mean, last, min, max, std), their history, and the calendar.  NO sub-meter values at all.
    targets: the 4 parts of the same bin, in kW  -> sub1 kitchen, sub2 laundry, sub3 water heater + AC, unmetered.
The sub-meters of the dataset are only the ANSWER KEY (training labels and scoring).

CONTEXTS (which history the model may see):
    realtime : the current bin + the past (lags, rolling)           -> a live display ("what runs now")
    offline  : also the next bins (leads, forward rolling)          -> a monthly bill breakdown, done afterwards

MODELS, per part:
    share        no learning: total x the usual share of the part at that hour and weekday (development rows only)
    gbm          LightGBM per part (fixed settings of 05), free outputs
    gbm_proj     gbm parts clipped >= 0, then scaled so they ADD UP to the measured total  (energy balance, exact)
    gbm_resid    gbm for sub1-3 only (clipped >= 0, scaled down if above the total); unmetered = total - their sum
    best_dev     whichever of gbm / gbm_proj / gbm_resid has the lowest mean RMSE over the 4 parts on dev_oof

SCORES per part (final test): MAE, RMSE, R2 and the usual NILM scores
    EA       estimation accuracy (Kolter & Johnson 2011): 1 - sum|p - y| / (2 sum y);  1 = perfect, 0 = useless
    share    share of the part in the test-period energy: predicted vs actual (the "bill breakdown")
    F1 on    ON/OFF detection: a part is ON when it uses more than ON_KW (kW, mean of the bin)
Protocol: dev_oof (4 forward folds, choices) + final (fit on all development rows, test once), as 05.

Outputs (results\50_nilm\): scores.csv, report.txt, predictions_<res>_<context>_<split>.csv, 01_rmse_parts.png,
    02_share.png, 03_example_day.png  (+ leaderboard rows, config 'nilm15' / 'nilm60')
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
RESOLUTIONS = [60, 15]                  # minutes per bin
CONTEXTS = ["realtime", "offline"]
ON_KW = {"sub1": 0.10, "sub2": 0.15, "sub3": 0.10, "unmet": 0.50}   # sub2 above the fridge; unmet above the base load
LEAD_HOURS = [0.25, 0.5, 1, 2, 4]       # offline only: how far the model may look ahead
FWD_ROLL_HOURS = [1, 2, 4]
N_BOOT = 1000
EXAMPLE_DAY = "2010-03-14"              # a Sunday in the final test, for 03_example_day.png
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed (sub3 standby fix)"
OUT = C.out_dir(__file__)
log = io.StringIO()
PARTS = ["sub1", "sub2", "sub3", "unmet"]
NAMES = {"sub1": "sub1 kitchen", "sub2": "sub2 laundry", "sub3": "sub3 heater+AC", "unmet": "unmetered"}
AGG = ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity"]
MODELS = ["share", "gbm", "gbm_proj", "gbm_resid"]
COLORS = {"share": "#bdbdbd", "gbm": "#9aa8b8", "gbm_proj": "#1e7f6a", "gbm_resid": "#b85f12"}
PART_COLORS = {"sub1": "#b85f12", "sub2": "#e0a040", "sub3": "#1e7f6a", "unmet": "#7a8ca3"}


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


def h2s(h, res):
    return max(int(round(h * 60 / res)), 1)


# ------------------------------------------------------------------------------------------------ data
def nilm_dataset(res, context):
    """Main-meter features and the 4 parts (kW) of the SAME bin. Rows: every feature and target known."""
    C.check_prepared()
    b = C.load_table(C.bins_stem(res))
    hours = res / 60.0
    stats = [f"{s}_{st}" for s in AGG for st in C.STATS if f"{s}_{st}" in b.columns]
    X = b[stats].copy()
    t = b.index
    mod = t.hour * 60 + t.minute
    X["Time_sin"], X["Time_cos"] = np.sin(2 * np.pi * mod / 1440.0), np.cos(2 * np.pi * mod / 1440.0)
    X["DayOfWeek_sin"], X["DayOfWeek_cos"] = np.sin(2 * np.pi * t.dayofweek / 7.0), np.cos(2 * np.pi * t.dayofweek / 7.0)
    X["DayOfYear_sin"], X["DayOfYear_cos"] = np.sin(2 * np.pi * t.dayofyear / 365.25), np.cos(2 * np.pi * t.dayofyear / 365.25)
    X["Is_Weekend"] = (t.dayofweek >= 5).astype(int)
    try:
        import holidays
        fr = holidays.France(years=range(t.year.min(), t.year.max() + 1))
        X["Is_Holiday"] = np.isin(t.date, list(fr.keys())).astype(int)
    except ImportError:
        X["Is_Holiday"] = 0
    X["Apparent_kVA"] = np.sqrt(b["Global_active_power_mean"] ** 2 + b["Global_reactive_power_mean"] ** 2)
    X["Power_factor"] = b["Global_active_power_mean"] / X["Apparent_kVA"].replace(0, np.nan)
    hist = {}
    lag_cols = ["Global_active_power_mean", "Global_active_power_max", "Global_active_power_std",
                "Global_reactive_power_mean", "Voltage_mean"]
    for col in lag_cols:
        for h in C.LAG_HOURS:
            if h * 60 >= res:
                hist[f"{col}_lag_{h:g}h"] = b[col].shift(h2s(h, res))
        for h in C.ROLL_HOURS:
            w = max(h2s(h, res), 2)
            r = b[col].shift(1).rolling(w, min_periods=w)
            hist[f"{col}_roll_mean_{h:g}h"], hist[f"{col}_roll_std_{h:g}h"] = r.mean(), r.std()
        if context == "offline":
            for h in LEAD_HOURS:
                if h * 60 >= res:
                    hist[f"{col}_lead_{h:g}h"] = b[col].shift(-h2s(h, res))
            for h in FWD_ROLL_HOURS:
                w = max(h2s(h, res), 2)
                hist[f"{col}_fwd_mean_{h:g}h"] = b[col][::-1].shift(1).rolling(w, min_periods=w).mean()[::-1]
    X = pd.concat([X, pd.DataFrame(hist, index=b.index)], axis=1)
    Y = pd.DataFrame({"sub1": b["Sub1_energy_kWh"] / hours, "sub2": b["Sub2_energy_kWh"] / hours,
                      "sub3": b["Sub3_energy_kWh"] / hours}, index=b.index)
    total = b["Global_active_power_mean"]
    Y["unmet"] = (total - Y[["sub1", "sub2", "sub3"]].sum(axis=1)).clip(lower=0)
    keep = X.drop(columns=["Power_factor"]).notna().all(axis=1) & Y.notna().all(axis=1)
    X["Power_factor"] = X["Power_factor"].fillna(1.0)
    return X[keep], Y[keep], total[keep]


# ------------------------------------------------------------------------------------------------ models
def share_model(Y, total, train_idx, pred_idx):
    """Total x usual share (hour x weekday) learned on train_idx."""
    key = lambda idx: idx.dayofweek * 24 + idx.hour
    tr = Y.loc[train_idx]
    sums = tr.groupby(key(train_idx)).sum()
    shares = sums.div(sums.sum(axis=1), axis=0)
    glob = tr.sum() / tr.sum().sum()
    sh = shares.reindex(key(pred_idx)).fillna(glob)
    sh.index = pred_idx
    return sh.mul(total.loc[pred_idx], axis=0)


def project(parts, total):
    """Clip >= 0 and scale so the parts add up to the measured total (all parts zero -> equal split)."""
    p = parts.clip(lower=0)
    s = p.sum(axis=1)
    out = p.div(s.replace(0, np.nan), axis=0).mul(total, axis=0)
    return out.fillna(pd.DataFrame({c: total / p.shape[1] for c in p.columns}))


def resid(parts, total):
    """sub1-3 clipped >= 0, scaled down only if their sum exceeds the total; unmetered = the rest."""
    s = parts[["sub1", "sub2", "sub3"]].clip(lower=0)
    over = (s.sum(axis=1) / total.replace(0, np.nan)).fillna(np.inf).clip(lower=1.0)
    s = s.div(over, axis=0)
    s["unmet"] = (total - s.sum(axis=1)).clip(lower=0)
    return s


def nilm_scores(y, p, part):
    m = C.metrics(y, p)
    y, p = np.asarray(y, float), np.asarray(p, float)
    on_t, on_p = y > ON_KW[part], p > ON_KW[part]
    tp, fp, fn = np.sum(on_t & on_p), np.sum(~on_t & on_p), np.sum(on_t & ~on_p)
    m["EA"] = 1 - np.abs(p - y).sum() / (2 * y.sum())
    m["F1_on"] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    m["on_share_pct"] = 100 * on_t.mean()
    return m


# ------------------------------------------------------------------------------------------------ main
C.banner(f"50_nilm  |  resolutions {RESOLUTIONS} min  |  contexts {CONTEXTS}  |  models {MODELS}  |  model {C.gbm_name()}  |  "
         f"elf_common v{C.VERSION}")
say("NILM = estimate the 4 parts of the CURRENT bin from the main meter only (no sub-meter inputs).")
rows, share_rows, stash = [], [], {}
gbm = C.model_fp("gbm")
for res in RESOLUTIONS:
    cname = "15x1" if res == 15 else "60x1"          # only for split / folds (horizon 1 -> gap 0, no purge)
    tag = f"nilm{res}"
    for context in CONTEXTS:
        X, Y, total = nilm_dataset(res, context)
        say(f"\n[{tag} {context}] bins {len(X):,} | features {X.shape[1]} (main meter only) | "
            f"mean kW: " + ", ".join(f"{p} {Y[p].mean():.3f}" for p in PARTS) + f" | total {total.mean():.3f}")
        dev, fin = C.split_dev_final(X.index, cname)
        preds = {"dev_oof": {}, "final": {}}
        raw = {}
        for p in PARTS:
            r = C.run_protocol(gbm, X, Y[p], cname, label=f"[{tag} {context}] {p}")
            raw[p] = r
        P_gbm = {"dev_oof": pd.DataFrame({p: raw[p]["oof"] for p in PARTS}).dropna(),
                 "final": pd.DataFrame({p: raw[p]["final"] for p in PARTS})}
        # share model on the same rows: dev_oof = fold by fold, final = all development rows
        Xd_idx = X.index[dev]
        sh_oof = []
        for tr, te in C.time_folds(dev.sum(), cname):
            sh_oof.append(share_model(Y, total, Xd_idx[tr], Xd_idx[te]))
        P_share = {"dev_oof": pd.concat(sh_oof).loc[P_gbm["dev_oof"].index],
                   "final": share_model(Y, total, Xd_idx, X.index[fin])}
        for split in ("dev_oof", "final"):
            g = P_gbm[split]
            tt = total.loc[g.index]
            preds[split] = {"share": P_share[split].loc[g.index], "gbm": g, "gbm_proj": project(g, tt), "gbm_resid": resid(g, tt)}
        mean_rmse = {m: np.mean([C.metrics(Y.loc[preds["dev_oof"][m].index, p], preds["dev_oof"][m][p])["RMSE"] for p in PARTS])
                     for m in ["gbm", "gbm_proj", "gbm_resid"]}
        best = min(mean_rmse, key=mean_rmse.get)
        for split in ("dev_oof", "final"):
            preds[split]["best_dev"] = preds[split][best]
        stash[(res, context)] = (preds, Y, total, best)

        for split in ("dev_oof", "final"):
            idx = preds[split]["gbm"].index
            out = pd.DataFrame(index=idx)
            out["total"] = total.loc[idx]
            for p in PARTS:
                out[f"actual_{p}"] = Y.loc[idx, p]
                for m in MODELS:
                    out[f"{m}_{p}"] = preds[split][m][p]
            out.to_csv(OUT / f"predictions_{res}min_{context}_{split}.csv")
            for m in MODELS + ["best_dev"]:
                for p in PARTS:
                    s = nilm_scores(Y.loc[idx, p], preds[split][m][p], p)
                    rows.append({"res": res, "context": context, "split": split, "model": m, "part": p, **s})
                    if split == "final" and m != "best_dev":
                        C.log_result(__file__, tag, f"{context}_{m}_{p}", split, Y.loc[idx, p], preds[split][m][p],
                                     notes="NILM: part of the same bin from main-meter features only")
            if split == "final":
                for m in MODELS:
                    act = Y.loc[idx].sum() / Y.loc[idx].sum().sum()
                    prd = preds[split][m].clip(lower=0).sum() / preds[split][m].clip(lower=0).sum().sum()
                    for p in PARTS:
                        share_rows.append({"res": res, "context": context, "model": m, "part": p,
                                           "actual_pct": 100 * act[p], "pred_pct": 100 * prd[p]})

        S = pd.DataFrame([r for r in rows if r["res"] == res and r["context"] == context and r["split"] == "final"])
        say(f"   best on dev_oof (mean RMSE over parts): {best}  ("
            + ", ".join(f"{m} {v:.4f}" for m, v in mean_rmse.items()) + ")")
        for metric, fmt in [("RMSE", 4), ("R2", 3), ("EA", 3), ("F1_on", 3)]:
            T = S[S.model.isin(MODELS)].pivot(index="model", columns="part", values=metric)[PARTS].loc[MODELS]
            say(f"   final {metric}:\n" + T.round(fmt).to_string())
        Sh = pd.DataFrame([r for r in share_rows if r["res"] == res and r["context"] == context and r["model"] == best])
        say(f"   share of test-period energy, actual vs {best}: "
            + " | ".join(f"{NAMES[r.part]} {r.actual_pct:.1f}% vs {r.pred_pct:.1f}%" for r in Sh.itertuples()))
        idx = preds["final"]["gbm"].index
        block = 1440 // res
        for p in PARTS:
            bt = C.block_bootstrap(Y.loc[idx, p], preds["final"][best][p], preds["final"]["share"][p], block=block, n_boot=N_BOOT)
            say(f"   {p}: {best} vs share (final RMSE): {bt['change_pct']:+.1f}%  95% CI {bt['ci_low']:+.1f} .. {bt['ci_high']:+.1f}")
        if best != "gbm":
            bt = [C.block_bootstrap(Y.loc[idx, p], preds["final"][best][p], preds["final"]["gbm"][p], block=block, n_boot=N_BOOT)
                  for p in PARTS]
            say(f"   {best} vs gbm (final RMSE): " + " | ".join(f"{p} {b['change_pct']:+.1f}% [{b['ci_low']:+.1f}, {b['ci_high']:+.1f}]"
                                                         for p, b in zip(PARTS, bt)))

    if len(CONTEXTS) == 2:
        S = pd.DataFrame([r for r in rows if r["res"] == res and r["split"] == "final" and r["model"] == "best_dev"])
        T = S.pivot(index="context", columns="part", values="RMSE")[PARTS]
        say(f"\n[nilm{res}] realtime vs offline, final RMSE of best_dev (kW):\n" + T.round(4).to_string())

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)
pd.DataFrame(share_rows).to_csv(OUT / "energy_share.csv", index=False)

# ---------------------------------------------------------------- plots
fin = scores[(scores.split == "final") & scores.model.isin(MODELS)]
fig, axes = plt.subplots(len(RESOLUTIONS), len(CONTEXTS), figsize=(6 * len(CONTEXTS), 4 * len(RESOLUTIONS)), squeeze=False)
for i, res in enumerate(RESOLUTIONS):
    for j, context in enumerate(CONTEXTS):
        a = axes[i, j]
        s = fin[(fin.res == res) & (fin.context == context)]
        x = np.arange(len(PARTS))
        for k, m in enumerate(MODELS):
            v = s[s.model == m].set_index("part").loc[PARTS, "RMSE"]
            a.bar(x + (k - 1.5) * 0.2, v, 0.2, color=COLORS[m], label=m)
        a.set_xticks(x); a.set_xticklabels([NAMES[p] for p in PARTS]); a.set_ylabel("RMSE (kW)")
        a.set_title(f"{res}-min bins, {context}")
        if i == 0 and j == 0:
            a.legend(fontsize=8)
fig.suptitle("NILM on the final test: error per part (lower = better)")
finish(fig, "01_rmse_parts.png")

sh = pd.DataFrame(share_rows)
fig, axes = plt.subplots(1, len(RESOLUTIONS), figsize=(6 * len(RESOLUTIONS), 4), squeeze=False)
for a, res in zip(axes[0], RESOLUTIONS):
    s = sh[(sh.res == res) & (sh.context == CONTEXTS[0])]
    labels = ["actual"] + MODELS
    left = np.zeros(len(labels))
    for p in PARTS:
        vals = [s[s.part == p].actual_pct.iloc[0]] + [s[(s.model == m) & (s.part == p)].pred_pct.iloc[0] for m in MODELS]
        a.barh(labels, vals, left=left, color=PART_COLORS[p], label=NAMES[p])
        left += np.array(vals)
    a.set_xlim(0, 100); a.set_xlabel("% of the test-period energy"); a.set_title(f"{res}-min bins, {CONTEXTS[0]}")
    a.invert_yaxis()
axes[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("The bill breakdown: who used the energy (Feb-Oct 2010)")
finish(fig, "02_share.png")

res0 = 15 if 15 in RESOLUTIONS else RESOLUTIONS[0]
preds, Y, total, best = stash[(res0, CONTEXTS[0])]
day = preds["final"][best].loc[EXAMPLE_DAY] if EXAMPLE_DAY in preds["final"][best].index.strftime("%Y-%m-%d") else None
if day is not None and len(day):
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    ax[0].stackplot(day.index, [Y.loc[day.index, p] for p in PARTS], colors=[PART_COLORS[p] for p in PARTS],
                    labels=[NAMES[p] for p in PARTS])
    ax[0].set_title(f"{EXAMPLE_DAY}: actual parts (sub-meters)"); ax[0].set_ylabel("kW"); ax[0].legend(fontsize=8, loc="upper left")
    ax[1].stackplot(day.index, [day[p].clip(lower=0) for p in PARTS], colors=[PART_COLORS[p] for p in PARTS])
    ax[1].plot(day.index, total.loc[day.index], color="black", lw=1, label="main meter")
    ax[1].set_title(f"NILM estimate ({best}, {CONTEXTS[0]}) from the main meter only"); ax[1].set_ylabel("kW")
    ax[1].legend(fontsize=8, loc="upper left")
    finish(fig, "03_example_day.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
