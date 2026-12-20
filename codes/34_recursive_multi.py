r"""
34_recursive_multi.py  -  recursive forecasting of EVERY input, not only the total   (2026-12-16)
=================================================================================================
Save as:  ELF_UCI_Household\codes\34_recursive_multi.py      Run: Spyder F5 or PowerShell.  About 15-30 min.
Needs 01 (elf_common >= 1.4). Compare with 33 (recursive of the active power alone).

IDEA. In 33 a recursive model could feed back only the active power, so it lost the other variables. Here, at each
15-min step, every input of the next step is forecast too, and fed back:
    sub1, sub2, sub3, unmetered  one-step models, clipped >= 0                        (non-negative parts)
    active power P               = sub1 + sub2 + sub3 + unmetered                      (energy balance, exact)
    reactive power Q             'sd'   : similar days = mean of the same quarter on the same weekday, 1-4 weeks back
                                 'model': a one-step model, like the parts
    voltage V                    persistence: the last known value (set by the grid, hardly moves within an hour)
    intensity I                  physics: I = 1000 * sqrt(P^2 + Q^2) / V   (A, from kW, kvar and V)
Features (same for every variant): for each of the 8 channels, the 15-min MEAN now, lags (15', 30', 1h, 2h, 4h, 1d,
2d, 1w) and rolling mean/std (1h, 2h, 4h, 1d), plus the calendar of the target quarter. No within-quarter statistics
(min, max, std, last): they cannot be forecast for future quarters.

VARIANTS (each with every model in MODELS):
    direct           4 models, one per step, P(O+k) from the information at the origin O              (reference)
    rec_P_only       one-step model of P; the other channels FROZEN at their last known value         (control)
    rec_multi_sd     every channel forecast and fed back; Q by similar days
    rec_multi_mq     every channel forecast and fed back; Q by its own one-step model
    rec_snap_sd/_mq  as above, but before a part forecast is FED BACK, a value below the ON threshold of that
                     sub-metering (ON_KW) is set to 0. Why: sub1/sub2 are 0 most of the time and jump to 1-2 kW when
                     on; the model forecasts an average (e.g. 0.1 kW), a value that almost never happens, and a tree
                     fed that value reads it as "just switched on" and forecasts a big load at the next step.
                     The OUTPUT forecast is not snapped (it stays the expected value).
Plus the reactive power itself: RMSE and R2 of similar days vs model, per step (is Q really that hard?).
Reference printed at the end: 05 direct 15x4 LightGBM with all 259 features, and 33 if it was run.

Outputs (results\34_recursive_multi\): scores.csv, reactive_scores.csv, predictions_final.csv, report.txt,
    01_rmse_by_step.png  (+ leaderboard rows)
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
STEPS = 4
MODELS = ["lgbm", "ridge"]                  # "extratrees" also possible (slower)
ET_PARAMS = dict(n_estimators=200, min_samples_leaf=20, max_features=0.5)
LAGS = [0, 1, 3, 7, 15, 95, 191, 671]       # bins back from the input time
ROLLS = [4, 8, 16, 96]
ON_KW = {"sub1": 0.10, "sub2": 0.15, "sub3": 0.10}   # snap threshold (kW, as in 50)
SIMILAR_WEEKS = 4                           # similar days for Q: same weekday, 1..4 weeks back
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed (sub3 standby fix)"
OUT = C.out_dir(__file__)
log = io.StringIO()
CFG = "15x4"
PARTS = ["sub1", "sub2", "sub3", "unmet"]
CH = ["P", "Q", "V", "I"] + PARTS
VARIANTS = ["direct", "rec_P_only", "rec_multi_sd", "rec_multi_mq", "rec_snap_sd", "rec_snap_mq"]
COLORS = {"direct": "#9aa8b8", "rec_P_only": "#b85f12", "rec_multi_sd": "#e0a040", "rec_multi_mq": "#d9d9d9",
          "rec_snap_sd": "#1e7f6a", "rec_snap_mq": "#7f77dd"}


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
t = b.index
S = pd.DataFrame(index=t)
S["P"] = b["Global_active_power_mean"]
S["Q"] = b["Global_reactive_power_mean"]
S["V"] = b["Voltage_mean"]
S["I"] = b["Global_intensity_mean"]
S["sub1"], S["sub2"], S["sub3"] = b["Sub1_energy_kWh"] / 0.25, b["Sub2_energy_kWh"] / 0.25, b["Sub3_energy_kWh"] / 0.25
S["unmet"] = (S["P"] - S[["sub1", "sub2", "sub3"]].sum(axis=1)).clip(lower=0)
A = {c: S[c].to_numpy(float) for c in CH}
Qsd = pd.concat([S["Q"].shift(672 * j) for j in range(1, SIMILAR_WEEKS + 1)], axis=1).mean(axis=1, skipna=True).to_numpy()
try:
    import holidays
    HOL = set(holidays.France(years=range(t.year.min(), t.year.max() + 2)).keys())
except ImportError:
    HOL = set()


def calendar(times):
    mod = times.hour * 60 + times.minute
    return {"Time_sin": np.sin(2 * np.pi * mod / 1440.0), "Time_cos": np.cos(2 * np.pi * mod / 1440.0),
            "DayOfWeek_sin": np.sin(2 * np.pi * times.dayofweek / 7.0), "DayOfWeek_cos": np.cos(2 * np.pi * times.dayofweek / 7.0),
            "DayOfYear_sin": np.sin(2 * np.pi * times.dayofyear / 365.25), "DayOfYear_cos": np.cos(2 * np.pi * times.dayofyear / 365.25),
            "Is_Weekend": np.asarray((times.dayofweek >= 5).astype(int)), "Is_Holiday": np.isin(times.date, list(HOL)).astype(int)}


def shift(arr, m):
    """value at O+m for every origin O (m may be negative)."""
    return pd.Series(arr).shift(-m).to_numpy()


def features(k, F=None):
    """Features for target O+k (input time O+k-1). F[c][m] = forecast of channel c at O+m (m=1..k-1); None -> actual."""
    out = {}
    for c in CH:
        for L in LAGS:
            m = k - 1 - L
            out[f"{c}_lag{L}"] = F[c][m] if (F is not None and m >= 1) else shift(A[c], m)
        for w in ROLLS:
            s = pd.Series(A[c])
            if F is None or k == 1:
                r = s.shift(-(k - 1)).rolling(w, min_periods=w)
                out[f"{c}_rm{w}"], out[f"{c}_rs{w}"] = r.mean().to_numpy(), r.std().to_numpy()
            else:
                na = w - (k - 1)
                s1 = s.rolling(na, min_periods=na).sum().to_numpy() + sum(F[c][m] for m in range(1, k))
                s2 = (s ** 2).rolling(na, min_periods=na).sum().to_numpy() + sum(F[c][m] ** 2 for m in range(1, k))
                mean = s1 / w
                out[f"{c}_rm{w}"] = mean
                out[f"{c}_rs{w}"] = np.sqrt(np.clip((s2 - w * mean ** 2) / (w - 1), 0, None))
    out.update(calendar(t + np.timedelta64(15 * k, "m")))
    return pd.DataFrame(out, index=t)


X1 = features(1)
Xd = {}
for k in range(1, STEPS + 1):
    Xd[k] = X1.copy()
    for c_, v in calendar(t + np.timedelta64(15 * k, "m")).items():
        Xd[k][c_] = v
TP = pd.DataFrame({k: shift(A["P"], k) for k in range(1, STEPS + 1)}, index=t)
T1 = pd.DataFrame({c: shift(A[c], 1) for c in CH}, index=t)               # one-step targets of every channel
QSD = pd.DataFrame({k: shift(Qsd, k) for k in range(1, STEPS + 1)}, index=t)
TQ = pd.DataFrame({k: shift(A["Q"], k) for k in range(1, STEPS + 1)}, index=t)
ok = X1.notna().all(axis=1) & TP.notna().all(axis=1) & T1.notna().all(axis=1) & QSD.notna().all(axis=1) & TQ.notna().all(axis=1)
idx = t[ok]
dev, fin = C.split_dev_final(idx, CFG)
dev_pos = np.where(dev)[0]
splits = [("dev_oof", (dev_pos[tr], dev_pos[te])) for tr, te in C.time_folds(len(dev_pos), CFG)] + \
         [("final", (dev_pos, np.where(fin)[0]))]
C.banner(f"34_recursive_multi  |  {STEPS} steps of 15 min  |  models {MODELS}  |  variants {VARIANTS}  |  "
         f"origins {ok.sum():,}  |  features {X1.shape[1]}  |  elf_common v{C.VERSION}")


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


# ------------------------------------------------------------------------------------------------ run
P = {s_: {} for s_ in ("dev_oof", "final")}         # P[split][(model, variant, k)] -> list of Series
Qf = {s_: {} for s_ in ("dev_oof", "final")}        # Q forecasts: (model, 'sd'/'model', k)
for name in MODELS:
    t0 = time.time()
    for split, (tr_rows, te_rows) in splits:
        tr, te = idx[tr_rows], idx[te_rows]
        pos = t.get_indexer(te)
        Xtr = X1.loc[tr]
        for k in range(1, STEPS + 1):                                         # direct
            est = make_est(name).fit(Xd[k].loc[tr], TP.loc[tr, k])
            P[split].setdefault((name, "direct", k), []).append(pd.Series(est.predict(Xd[k].loc[te]), index=te))
        one = {c: make_est(name).fit(Xtr, T1.loc[tr, c]) for c in ["P", "Q"] + PARTS}   # one-step models
        for variant in VARIANTS[1:]:
            F = {c: {} for c in CH}
            for k in range(1, STEPS + 1):
                Xk = X1 if k == 1 else features(k, F)
                Xte = Xk.iloc[pos]
                full = lambda v: (lambda a: (a.__setitem__(pos, v), a)[1])(np.full(len(t), np.nan))
                if variant == "rec_P_only":
                    p = one["P"].predict(Xte)
                    F["P"][k] = full(p)
                    for c in CH:
                        if c != "P":                                          # frozen at the last known value
                            F[c][k] = shift(A[c], 0)
                else:
                    parts = {c: np.clip(one[c].predict(Xte), 0, None) for c in PARTS}
                    p = sum(parts.values())
                    q = QSD.loc[te, k].to_numpy() if variant.endswith("_sd") else one["Q"].predict(Xte)
                    v = A["V"][t.get_indexer(te)]                             # persistence of V at the origin
                    for c in PARTS:
                        fb = parts[c]
                        if variant.startswith("rec_snap") and c in ON_KW:
                            fb = np.where(fb < ON_KW[c], 0.0, fb)
                        F[c][k] = full(fb)
                    F["P"][k], F["Q"][k], F["V"][k] = full(p), full(q), full(v)
                    F["I"][k] = full(1000 * np.sqrt(p ** 2 + q ** 2) / v)
                    if variant.startswith("rec_multi"):
                        Qf[split].setdefault((name, variant.split("_")[-1], k), []).append(pd.Series(q, index=te))
                P[split].setdefault((name, variant, k), []).append(pd.Series(p, index=te))
        print(f"   {name}: {split} done ({time.time() - t0:.0f} s)")
for d_ in (P, Qf):
    for split in d_:
        for key in list(d_[split]):
            d_[split][key] = pd.concat(d_[split][key]).sort_index()

# ------------------------------------------------------------------------------------------------ scores
rows, qrows = [], []
for split in ("dev_oof", "final"):
    common = P[split][(MODELS[0], "direct", 1)].index
    out = pd.DataFrame(index=common)
    for k in range(1, STEPS + 1):
        out[f"actual_{k}"] = TP.loc[common, k]
    out["actual_hour"] = out[[f"actual_{k}" for k in range(1, STEPS + 1)]].mean(axis=1)
    for m in MODELS:
        for v in VARIANTS:
            for k in range(1, STEPS + 1):
                out[f"{m}_{v}_{k}"] = P[split][(m, v, k)].loc[common]
                rows.append({"split": split, "model": m, "variant": v, "target": f"step {k}",
                             **C.metrics(out[f"actual_{k}"], out[f"{m}_{v}_{k}"])})
            out[f"{m}_{v}_hour"] = out[[f"{m}_{v}_{k}" for k in range(1, STEPS + 1)]].mean(axis=1)
            rows.append({"split": split, "model": m, "variant": v, "target": "hour mean",
                         **C.metrics(out["actual_hour"], out[f"{m}_{v}_hour"])})
            if split == "final":
                C.log_result(__file__, "15x4", f"{m}_{v}_step{STEPS}", split, out[f"actual_{STEPS}"], out[f"{m}_{v}_{STEPS}"],
                             notes="channel means + calendar; recursive forecasts of every input")
        for meth in ("sd", "mq"):
            for k in range(1, STEPS + 1):
                q = Qf[split][(m, meth, k)].loc[common]
                qrows.append({"split": split, "model": m, "Q method": "similar days" if meth == "sd" else "model",
                              "step": k, **C.metrics(TQ.loc[common, k], q)})
    if split == "final":
        out.to_csv(OUT / "predictions_final.csv")
        FIN = out
scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)
qs = pd.DataFrame(qrows)
qs.to_csv(OUT / "reactive_scores.csv", index=False)

for split in ("dev_oof", "final"):
    T = scores[scores.split == split].pivot_table(index=["model", "variant"], columns="target", values="RMSE")
    T = T[[f"step {k}" for k in range(1, STEPS + 1)] + ["hour mean"]]
    say(f"\nActive power RMSE (kW), {split}:\n" + T.round(4).to_string())

say("\nReactive power forecasts used inside the recursion (final), RMSE (kvar) / R2 per step:")
Tq = qs[qs.split == "final"].assign(v=lambda d: d.RMSE.round(4).astype(str) + " / " + d.R2.round(2).astype(str))
say(Tq.pivot_table(index=["model", "Q method"], columns="step", values="v", aggfunc="first").to_string())

say("\nBootstrap (final, by day), step 4 and hour mean:")
for m in MODELS:
    for a, b_ in [("rec_snap_sd", "rec_multi_sd"), ("rec_snap_sd", "rec_P_only"), ("rec_snap_sd", "direct"),
                  ("rec_snap_mq", "rec_snap_sd")]:
        for col, lab in ((str(STEPS), f"step {STEPS}"), ("hour", "hour mean")):
            bt = C.block_bootstrap(FIN[f"actual_{col}"], FIN[f"{m}_{a}_{col}"], FIN[f"{m}_{b_}_{col}"], block=96, n_boot=N_BOOT)
            say(f"   {m:6s} {a} vs {b_} ({lab}): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")

ref = C.P.RESULTS_DIR / "05_baseline_models" / "predictions_15x4_final.csv"
if ref.exists():
    r = pd.read_csv(ref, index_col=0, parse_dates=True)
    g = next((x for x in ("lgbm", "histgb") if x in r.columns), None)
    yc = next((x for x in ("actual", "y") if x in r.columns), None)
    if g and yc:
        say(f"\nReference: 05 direct 15x4 {g} with ALL 259 features (its own rows): RMSE {C.metrics(r[yc], r[g])['RMSE']:.4f}")
r33 = C.P.RESULTS_DIR / "33_recursive" / "scores.csv"
if r33.exists():
    s33 = pd.read_csv(r33)
    s33 = s33[(s33.split == "final") & (s33.target == f"step {STEPS}") & s33.model.isin(MODELS)]
    say("Reference: 33 (active-power history only), step 4 RMSE: "
        + ", ".join(f"{r_.model} {r_.strategy} {r_.RMSE:.4f}" for r_ in s33.itertuples()))

fig, ax = plt.subplots(1, len(MODELS), figsize=(6 * len(MODELS), 4.3), squeeze=False)
s = scores[(scores.split == "final") & scores.target.str.startswith("step")]
for a, m in zip(ax[0], MODELS):
    for v in VARIANTS:
        d = s[(s.model == m) & (s.variant == v)].sort_values("target")
        a.plot(range(1, STEPS + 1), d.RMSE, marker="o", color=COLORS[v], label=v, ls="-" if v == "direct" else "--")
    a.set_xticks(range(1, STEPS + 1)); a.set_xticklabels([f"+{15 * k}'" for k in range(1, STEPS + 1)])
    a.set_title(f"{m} - final test"); a.set_ylabel("RMSE (kW)"); a.legend(fontsize=8)
fig.suptitle("Recursive with every input forecast (green, purple) vs frozen inputs (orange) vs direct (grey)")
finish(fig, "01_rmse_by_step.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
