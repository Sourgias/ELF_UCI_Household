r"""
31_bottom_up_plus.py  -  make the bottom-up better: better part models, ensembles of parts, blends with the best 2D   (2026-12-08)
==============================================================================================================================
Save as:  ELF_UCI_Household\codes\31_bottom_up_plus.py      Run: Spyder, F5.  About 30-60 min (tuned models have more trees).
Needs 01 (elf_common >= 1.4), 05, 10 (best_params.json + predictions).

STARTING POINT (30): bottom-up = sum of 4 part forecasts (sub1, sub2, sub3, unmet), each a LightGBM with the fixed settings
of 05 -> best model of the project at 15x1, tie with the best 2D at 60x1, no gain at 15x4.

VARIANTS (same OOF protocol for every part: forward folds on dev, then fit on all dev -> final):
    bu_05        parts with the fixed LightGBM of 05                         (= 30, recomputed here on all OOF rows)
    bu_lgbm10    parts with the TUNED LightGBM settings of 10 for that config  (tuned for the total; no new tuning)
    bu_xgb10     parts with the TUNED XGBoost settings of 10
    bu_ens       every part = mean of its lgbm10 and xgb10 forecasts, then summed
BLENDS with the best 2D forecast (mean of the tuned models, 10), weight chosen on dev_oof only:
    blend_bu_2D  w * bu_ens + (1 - w) * best_2D            (w on a 0.05 grid, chosen on dev_oof)
    mean_bu_2D   0.5 * bu_ens + 0.5 * best_2D              (no fitting at all)
All forecasts are compared on identical rows; day-block bootstrap on the final test vs bu_05 and vs best_2D.

Outputs (results\31_bottom_up_plus\): scores.csv, predictions_<config>_<split>.csv (incl. the part forecasts), blend_weights.json,
    report.txt, 01_rmse.png  (+ leaderboard rows)
"""
import io
import json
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
PART_MODELS = ["05", "lgbm10", "xgb10"]     # which part-model sets to build ("05" is always needed as the reference)
N_FOLDS = 4
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed (sub3 standby fix)"
OUT = C.out_dir(__file__)
log = io.StringIO()
PARTS = ["sub1", "sub2", "sub3", "unmet"]
BEST_FILE = C.P.RESULTS_DIR / "10_tuning" / "best_params.json"
BEST = json.loads(BEST_FILE.read_text()) if BEST_FILE.exists() else {}


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


def make_fp(kind, name):
    """fit_predict for a part-model set; None if not available (library missing / no tuned settings)."""
    if kind == "05":
        return C.model_fp("gbm")
    key = {"lgbm10": f"lgbm_{name}", "xgb10": f"xgb_{name}"}[kind]
    if key not in BEST:
        return None
    p, n = dict(BEST[key]["params"]), int(BEST[key]["n_trees"])
    try:
        if kind == "lgbm10":
            import lightgbm as lgb

            def fp(Xa, ya, Xb):
                m = lgb.LGBMRegressor(**p, n_estimators=n, subsample_freq=1, random_state=C.RANDOM_STATE, n_jobs=-1, verbose=-1)
                return m.fit(Xa, ya).predict(Xb)
        else:
            import xgboost as xgb

            def fp(Xa, ya, Xb):
                m = xgb.XGBRegressor(**p, n_estimators=n, tree_method="hist", random_state=C.RANDOM_STATE, n_jobs=-1)
                return m.fit(Xa, ya).predict(Xb)
    except ImportError:
        return None
    return fp


def best2d(name, split):
    f = C.P.RESULTS_DIR / "10_tuning" / f"predictions_{name}_{split}.csv"
    if not f.exists():
        return None
    b = pd.read_csv(f, index_col=0, parse_dates=True)
    return b["mean_of_tuned"] if "mean_of_tuned" in b.columns else None


C.banner(f"31_bottom_up_plus  |  configs {CONFIGS}  |  part models {PART_MODELS}  |  tuned settings from 10: "
         f"{'found' if BEST else 'NOT FOUND'}  |  elf_common v{C.VERSION}")
rows, store, weights = [], {}, {}
for name in CONFIGS:
    d = C.make_dataset(name)
    X, Y, c = d["X"], d["Y"], d["cfg"]
    h = c["hours"]
    Ykw = pd.DataFrame({"sub1": Y["sub1"] / h, "sub2": Y["sub2"] / h, "sub3": Y["sub3"] / h, "unmet": Y["unmet"]}, index=Y.index)
    parts = {"oof": {}, "final": {}}
    built = []
    for kind in PART_MODELS:
        fp = make_fp(kind, name)
        if fp is None:
            say(f"   [{name}] part models '{kind}': not available (library missing or no tuned settings in 10) -> skipped")
            continue
        for part in PARTS:
            r = C.run_protocol(fp, X, Ykw[part], name, N_FOLDS, label=f"[{name}] {kind} {part}", verbose=False)
            parts["oof"][(kind, part)], parts["final"][(kind, part)] = r["oof"], r["final"]
            print(f"   [{name}] {kind:6s} {part:5s} done in {r['seconds']:.0f} s")
        built.append(kind)
    for split, key in (("dev_oof", "oof"), ("final", "final")):
        Pp = pd.DataFrame(parts[key]).dropna()
        D = pd.DataFrame(index=Pp.index)
        for kind in built:
            D[f"bu_{kind}"] = Pp[[(kind, p) for p in PARTS]].sum(axis=1)
        ens_kinds = [k for k in built if k != "05"] or built
        D["bu_ens"] = sum(Pp[[(k, p) for k in ens_kinds]].mean(axis=1) for p in PARTS)
        b2 = best2d(name, split)
        if b2 is not None:
            D = D.join(b2.rename("best_2D_10"), how="inner")
        f05 = C.P.RESULTS_DIR / "05_baseline_models" / f"predictions_{name}_{split}.csv"
        if f05.exists():
            b = pd.read_csv(f05, index_col=0, parse_dates=True)
            g = next((x for x in ("lgbm", "histgb") if x in b.columns), None)
            if g:
                D = D.join(b[[g]].rename(columns={g: "direct_05"}), how="inner")
        D = D.dropna()
        store[(name, split)] = [D, Y["active"].loc[D.index], Pp.loc[D.index]]
    # blend weight on dev_oof only
    D, yy, _ = store[(name, "dev_oof")]
    if "best_2D_10" in D.columns:
        grid = np.round(np.arange(0, 1.0001, 0.05), 2)
        rm = [C.metrics(yy, w * D["bu_ens"] + (1 - w) * D["best_2D_10"])["RMSE"] for w in grid]
        w = float(grid[int(np.argmin(rm))])
        weights[name] = w
        for split in ("dev_oof", "final"):
            D_, y_, _ = store[(name, split)]
            D_["blend_bu_2D"] = w * D_["bu_ens"] + (1 - w) * D_["best_2D_10"]
            D_["mean_bu_2D"] = 0.5 * D_["bu_ens"] + 0.5 * D_["best_2D_10"]
    for split in ("dev_oof", "final"):
        D, yy, Pp = store[(name, split)]
        out = D.assign(actual=yy)
        for (k, p) in Pp.columns:
            out[f"part_{k}_{p}"] = Pp[(k, p)]
        out.to_csv(OUT / f"predictions_{name}_{split}.csv")
        for col in D.columns:
            m = C.metrics(yy, D[col])
            rows.append({"config": name, "split": split, "model": col, "rows": len(D), **m})
            if col.startswith(("bu_", "blend_", "mean_bu")):
                C.log_result(__file__, name, col, split, yy, D[col], notes="bottom-up variants; parts out-of-fold")
    T = pd.DataFrame([r for r in rows if r["config"] == name])
    say(f"\n[{name}] RMSE (kW)  | dev_oof rows {len(store[(name, 'dev_oof')][0]):,} | final {len(store[(name, 'final')][0]):,}"
        + (f" | blend weight on bu_ens (dev_oof): {weights[name]:.2f}" if name in weights else ""))
    say(T.pivot(index="model", columns="split", values="RMSE")[["dev_oof", "final"]].sort_values("dev_oof").round(4).to_string())
    D, yy, _ = store[(name, "final")]
    cand = T[(T.split == "dev_oof") & T.model.str.startswith(("bu_", "blend_", "mean_bu"))].sort_values("RMSE")["model"].iloc[0]
    say(f"   best variant on dev_oof: {cand}")
    for ref in [r for r in ("bu_05", "best_2D_10", "direct_05") if r in D.columns and r != cand]:
        bt = C.block_bootstrap(yy, D[cand], D[ref], block=c["spd"], n_boot=N_BOOT)
        say(f"   {cand} vs {ref} (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)
C.save_json(weights, OUT / "blend_weights.json")

# ---------------------------------------------------------------- plot
cfgs = [c for c in CONFIGS if (c, "final") in store]
fig, ax = plt.subplots(1, len(cfgs), figsize=(5.5 * len(cfgs), 4.2))
for a, name in zip(np.atleast_1d(ax), cfgs):
    s = scores[(scores.config == name) & (scores.split == "final")].sort_values("RMSE", ascending=False)
    col = ["#1baf7a" if m.startswith("bu_") else "#7f77dd" if m.startswith(("blend", "mean_bu")) else "#9a9a9a" for m in s.model]
    a.barh(s.model, s.RMSE, color=col)
    a.set_xlim(s.RMSE.min() * 0.97, s.RMSE.max() * 1.01); a.set_title(f"{name} - final test"); a.set_xlabel("RMSE (kW)")
fig.suptitle("Bottom-up variants (green), blends with the best 2D (purple), references (grey)")
finish(fig, "01_rmse.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
