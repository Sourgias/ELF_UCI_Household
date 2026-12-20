r"""
32_reconciliation.py  -  make the total and the parts agree, the principled way (MinT reconciliation)   (2026-12-16)
=====================================================================================================================
Save as:  ELF_UCI_Household\codes\32_reconciliation.py      Run: Spyder F5 or PowerShell.  1-3 min, NO model training.
Needs 31 (its saved predictions) and elf_common >= 1.4.

IDEA. For every time step we already have 5 forecasts that do not add up: the total (direct model) and the 4 parts
(sub1, sub2, sub3, unmetered). Reconciliation changes all 5 so that total = sum of parts EXACTLY, and spreads the
correction by how much each forecast is usually wrong and which errors move together.
    hierarchy  y = S b,  y = [total, sub1, sub2, sub3, unmet],  b = the 4 parts,  S = [[1 1 1 1], I4]
    reconciled parts  b~ = (S' W^-1 S)^-1 S' W^-1 y^,   reconciled total = sum(b~)
    W = covariance of the base-forecast errors, estimated on the development out-of-fold predictions (dev_oof) only.
Methods (Wickramasuriya, Athanasopoulos & Hyndman 2019, JASA, doi 10.1080/01621459.2018.1448825):
    bottom_up     sum of the part forecasts (the direct total is ignored)             = bu of 30/31
    ols           W = I: the 5 forecasts are trusted equally
    wls           W = diagonal of the error variances: noisy forecasts move more
    mint          W = shrunk full covariance (Schafer-Strimmer): also uses which errors move together
    mint_hourly   as mint, but one W per hour of the day (errors are larger at the evening peak than at night)
    mint_nonneg   mint, then parts that came out negative are fixed at 0 and the rest is solved again (exact sum kept)
Two sets of base forecasts:
    tuned : parts = mean of the tuned LightGBM and XGBoost part models of 31 (as its bu_ens), total = best_2D_10
    05    : parts = LightGBM parts of 05 settings, total = direct_05
Reference: blend_bu_2D of 31 (the best model of the project so far).

Outputs (results\32_reconciliation\): scores.csv, parts_scores.csv, predictions_<config>_<split>.csv, report.txt,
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
BASES = ["tuned", "05"]
METHODS = ["bottom_up", "ols", "wls", "mint", "mint_hourly", "mint_nonneg"]
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed (sub3 standby fix)"
OUT = C.out_dir(__file__)
IN = C.P.RESULTS_DIR / "31_bottom_up_plus"
log = io.StringIO()
PARTS = ["sub1", "sub2", "sub3", "unmet"]
S = np.vstack([np.ones((1, 4)), np.eye(4)])          # 5 x 4 summing matrix


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


# ------------------------------------------------------------------------------------------------ reconciliation
def shrink_cov(E):
    """Schafer-Strimmer shrinkage of the error covariance towards its diagonal (as in MinT-shrink). E: n x 5 errors."""
    E = E - E.mean(axis=0)
    n = len(E)
    sd = E.std(axis=0, ddof=1)
    Z = E / sd
    R = (Z.T @ Z) / (n - 1)
    Wk = np.einsum("ki,kj->kij", Z, Z)
    var_r = n / (n - 1) ** 3 * ((Wk - Wk.mean(axis=0)) ** 2).sum(axis=0)
    off = ~np.eye(E.shape[1], dtype=bool)
    lam = float(np.clip(var_r[off].sum() / (R[off] ** 2).sum(), 0, 1))
    Rs = (1 - lam) * R
    np.fill_diagonal(Rs, 1.0)
    return Rs * np.outer(sd, sd), lam


def G_matrix(W):
    Wi = np.linalg.inv(W)
    return np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)            # 4 x 5


def reconcile(Yhat, W):
    """Yhat: n x 5 base forecasts -> n x 4 reconciled parts."""
    return Yhat @ G_matrix(W).T


def reconcile_nonneg(Yhat, W, max_iter=4):
    """MinT, then parts below 0 are fixed at 0 and the others solved again (weighted LS on the remaining columns)."""
    Wi = np.linalg.inv(W)
    B = Yhat @ G_matrix(W).T
    active = np.ones_like(B, dtype=bool)
    for _ in range(max_iter):
        neg = active & (B < 0)
        if not neg.any():
            break
        active &= ~neg
        for pattern in np.unique(active, axis=0):
            rows = (active == pattern).all(axis=1)
            cols = np.where(pattern)[0]
            Bn = np.zeros((rows.sum(), 4))
            if len(cols):
                Sa = S[:, cols]
                Ga = np.linalg.solve(Sa.T @ Wi @ Sa, Sa.T @ Wi)
                Bn[:, cols] = Yhat[rows] @ Ga.T
            B[rows] = Bn
    return np.clip(B, 0, None)


def fit_W(method, E):
    if method == "ols":
        return np.eye(5), None
    if method == "wls":
        return np.diag(E.var(axis=0, ddof=1)), None
    return shrink_cov(E)


# ------------------------------------------------------------------------------------------------ data
def load(name, split, Ykw):
    f = IN / f"predictions_{name}_{split}.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found -> run 31_bottom_up_plus.py first")
    P = pd.read_csv(f, index_col=0, parse_dates=True)
    bases = {}
    tuned = [k for k in ("lgbm10", "xgb10") if f"part_{k}_sub1" in P.columns]
    if tuned and "best_2D_10" in P.columns:
        parts = pd.DataFrame({p: P[[f"part_{k}_{p}" for k in tuned]].mean(axis=1) for p in PARTS})
        bases["tuned"] = (P["best_2D_10"], parts)
    if "part_05_sub1" in P.columns and "direct_05" in P.columns:
        bases["05"] = (P["direct_05"], pd.DataFrame({p: P[f"part_05_{p}"] for p in PARTS}))
    refs = P[[c for c in ("blend_bu_2D", "bu_ens", "best_2D_10", "direct_05") if c in P.columns]]
    return bases, refs, P["actual"], Ykw.loc[P.index]


# ------------------------------------------------------------------------------------------------ main
C.banner(f"32_reconciliation  |  configs {CONFIGS}  |  bases {BASES}  |  methods {METHODS}  |  elf_common v{C.VERSION}")
rows, prows = [], []
for name in CONFIGS:
    d = C.make_dataset(name, verbose=False)
    h = d["cfg"]["hours"]
    Y = d["Y"]
    Ykw = pd.DataFrame({"sub1": Y["sub1"] / h, "sub2": Y["sub2"] / h, "sub3": Y["sub3"] / h, "unmet": Y["unmet"]})
    data = {split: load(name, split, Ykw) for split in ("dev_oof", "final")}
    out = {split: pd.DataFrame(index=data[split][2].index) for split in data}
    for split in out:
        out[split] = out[split].join(data[split][1])
    for base in BASES:
        if base not in data["dev_oof"][0]:
            say(f"[{name}] base '{base}' not in the 31 predictions -> skipped")
            continue
        # base forecasts and errors on dev_oof (W is estimated here only)
        tot_d, parts_d = data["dev_oof"][0][base]
        Yh_d = np.column_stack([tot_d.values, parts_d[PARTS].values])
        Yt_d = np.column_stack([data["dev_oof"][2].values, data["dev_oof"][3][PARTS].values])
        E = Yt_d - Yh_d
        hours_d = tot_d.index.hour
        lam_info = {}
        for split in ("dev_oof", "final"):
            tot, parts = data[split][0][base]
            Yh = np.column_stack([tot.values, parts[PARTS].values])
            hrs = tot.index.hour
            for m in METHODS:
                if m == "bottom_up":
                    B = parts[PARTS].values
                elif m == "mint_hourly":
                    B = np.zeros((len(Yh), 4))
                    for hh in range(24):
                        W, _ = shrink_cov(E[hours_d == hh])
                        sel = hrs == hh
                        B[sel] = reconcile(Yh[sel], W)
                elif m == "mint_nonneg":
                    W, _ = shrink_cov(E)
                    B = reconcile_nonneg(Yh, W)
                else:
                    W, lam = fit_W(m, E)
                    lam_info[m] = lam
                    B = reconcile(Yh, W)
                col = f"{base}_{m}"
                out[split][col] = B.sum(axis=1)
                if split == "final":
                    yp = data[split][3][PARTS].values
                    for k, p in enumerate(PARTS):
                        prows.append({"config": name, "base": base, "method": m, "part": p,
                                      "RMSE_kW": float(np.sqrt(np.mean((B[:, k] - yp[:, k]) ** 2))),
                                      "neg_pct": float(100 * np.mean(B[:, k] < 0))})
            if split == "final":
                yp = data[split][3][PARTS].values
                for k, p in enumerate(PARTS):
                    prows.append({"config": name, "base": base, "method": "base (unreconciled)", "part": p,
                                  "RMSE_kW": float(np.sqrt(np.mean((parts[p].values - yp[:, k]) ** 2))),
                                  "neg_pct": float(100 * np.mean(parts[p].values < 0))})
        if lam_info.get("mint") is not None:
            corr = np.corrcoef(E.T)
            say(f"[{name}] base {base}: shrinkage lambda {lam_info['mint']:.3f} | error correlation total vs parts: "
                + ", ".join(f"{p} {corr[0, k + 1]:+.2f}" for k, p in enumerate(PARTS)))

    for split in ("dev_oof", "final"):
        D = out[split].dropna()
        yy = data[split][2].loc[D.index]
        D.assign(actual=yy).to_csv(OUT / f"predictions_{name}_{split}.csv")
        for col in D.columns:
            rows.append({"config": name, "split": split, "model": col, "rows": len(D), **C.metrics(yy, D[col])})
            if split == "final" and col not in ("blend_bu_2D", "bu_ens", "best_2D_10", "direct_05"):
                C.log_result(__file__, name, col, split, yy, D[col], notes="reconciliation of the 31 predictions; W from dev_oof")
    T = pd.DataFrame([r for r in rows if r["config"] == name]).pivot(index="model", columns="split", values="RMSE")
    say(f"\n[{name}] total RMSE (kW)\n" + T[["dev_oof", "final"]].sort_values("dev_oof").round(4).to_string())
    D = out["final"].dropna()
    yy = data["final"][2].loc[D.index]
    Dd = out["dev_oof"].dropna()
    yd = data["dev_oof"][2].loc[Dd.index]
    cands = [c for c in Dd.columns if c.split("_", 1)[0] in BASES and c.split("_", 1)[1] != "bottom_up"]
    best = min(cands, key=lambda c: C.metrics(yd, Dd[c])["RMSE"])
    say(f"   best reconciliation on dev_oof: {best}")
    for ref in ("blend_bu_2D", "bu_ens", "best_2D_10", f"{best.split('_', 1)[0]}_bottom_up"):
        if ref in D.columns and ref != best:
            bt = C.block_bootstrap(yy, D[best], D[ref], block=d["cfg"]["spd"], n_boot=N_BOOT)
            say(f"   {best} vs {ref} (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")
    Pr = pd.DataFrame([r for r in prows if r["config"] == name and r["base"] == best.split("_", 1)[0]])
    if len(Pr):
        say(f"   part RMSE (kW) / % negative, final, base {best.split('_', 1)[0]}:")
        tab = Pr.pivot(index="method", columns="part", values="RMSE_kW")[PARTS].round(4)
        neg = Pr.pivot(index="method", columns="part", values="neg_pct")[PARTS].round(1)
        say(tab.astype(str).add(" / ").add(neg.astype(str) + "%").to_string())

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)
pd.DataFrame(prows).to_csv(OUT / "parts_scores.csv", index=False)

fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5.5 * len(CONFIGS), 5), squeeze=False)
for a, name in zip(ax[0], CONFIGS):
    s = scores[(scores.config == name) & (scores.split == "final")].sort_values("RMSE", ascending=False)
    col = ["#3a6fb0" if m == "blend_bu_2D" else "#1e7f6a" if "mint" in m else "#9aa8b8" for m in s.model]
    a.barh(s.model, s.RMSE, color=col)
    a.set_xlim(s.RMSE.min() * 0.97, s.RMSE.max() * 1.01); a.set_title(f"{name} - final test"); a.set_xlabel("RMSE (kW)")
    a.tick_params(axis="y", labelsize=8)
fig.suptitle("Reconciled forecasts (green = MinT) vs the blend of 31 (blue)")
finish(fig, "01_rmse.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
