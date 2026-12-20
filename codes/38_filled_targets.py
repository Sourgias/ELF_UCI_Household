r"""
38_filled_targets.py  -  invented (forward-filled) minutes: do they flatter the scores, and should training skip them?
=========================================================================================================================
Save as:  ELF_UCI_Household\codes\38_filled_targets.py      Run: Spyder F5 or PowerShell (python -u).  About 10-20 min.
Needs:    01 (elf_common >= 1.4). For the re-scoring of the final model: results\32_reconciliation\predictions_*.csv.

WHAT
  Minutes missing in the raw file were filled with the last measured value (01: forward fill), so a filled
  stretch is a flat copy of the past. A target bin with invented minutes ("filled target", make_dataset info)
  is partly a copy of the last known value. Because the load at t+1 looks so much like the load at t
  (high autocorrelation), a model that leans on "now" lands almost exactly on such a target: its score
  looks better than it is. In the final test 976 of 26,207 15-min targets (3.7%) are filled, mostly
  Aug-Sep 2010; in development only 819 (0.8%).

PARTS
  A  scoring: every model scored on ALL target rows and on REAL rows only (no invented minute in the target),
     for persistence, LightGBM (05 settings) and the final model of 32 (from its saved predictions).
  B  training: the same LightGBM trained with filled-target rows left out (weight 0) vs trained on all rows.
     Both are scored on REAL rows only.

RULE, WRITTEN BEFORE RUNNING
  B counts as BETTER only if it beats "train on all" on dev_oof (real rows) by more than 1% AND the bootstrap
  95% CI of the final test (real rows) lies below 0. Expectation: B changes little (0.8% of training rows);
  A shows that the test scores of every model rise a little on real rows, most for persistence.

Outputs (results\38_filled_targets\): scores.csv, filled_share.csv, report.txt, 01_all_vs_real.png
    (+ leaderboard rows, split names final_real / dev_oof_real)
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
import paths as P

# ------------------------------------------------------------------------------------------------ SETTINGS
CONFIGS = ["15x1", "60x1", "15x4"]
REF_DIR = "32_reconciliation"
REF_COL = "tuned_mint_nonneg"
WIN_PCT = 1.0
N_BOOT = 1000
OVERWRITE = False
SHOW_PLOTS = False
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed"
OUT = C.out_dir(__file__)
log = io.StringIO()


def say(*a):
    print(*a, flush=True)
    print(*a, file=log)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


if (OUT / "scores.csv").exists() and not OVERWRITE:
    print(f"{OUT / 'scores.csv'} exists. Set OVERWRITE = True to run again.")
    sys.exit()

C.banner(f"38_filled_targets  |  configs {CONFIGS}  |  model {C.gbm_name()}  |  elf_common v{C.VERSION}")
rows, share_rows = [], []
for name in CONFIGS:
    t0 = time.time()
    d = C.make_dataset(name)
    X, y, c = d["X"], d["Y"]["active"], d["cfg"]
    filled = d["info"]["filled_target"].astype(bool)
    dev, fin = C.split_dev_final(X.index, name)
    for lab, m in (("dev", dev), ("final", fin)):
        f = filled[m]
        share_rows.append({"config": name, "split": lab, "rows": len(f), "filled": int(f.sum()), "filled_pct": 100 * f.mean()})
        say(f"[{name}] {lab:5s}: filled targets {int(f.sum()):,} of {len(f):,} ({100 * f.mean():.2f}%)")
    mf = filled[fin].groupby(X.index[fin].to_period("M")).mean() * 100
    say(f"   final test, % filled per month: " + ", ".join(f"{k.strftime('%b')} {v:.1f}" for k, v in mf.items()))

    # ---- part B: LightGBM, train on all vs leave filled-target rows out
    base = C.model_fp("gbm")

    def fp_skip(Xa, ya, Xb):
        keep = ~filled.reindex(Xa.index).values
        return base(Xa[keep], ya[keep], Xb)

    r_all = C.run_protocol(base, X, y, name, label="all ", verbose=False)
    r_skp = C.run_protocol(fp_skip, X, y, name, label="skip", verbose=False)

    # ---- part A: scores on all rows and on real rows
    ref = {}
    for split in ("dev_oof", "final"):
        f = P.RESULTS_DIR / REF_DIR / f"predictions_{name}_{split}.csv"
        ref[split] = pd.read_csv(f, index_col=0, parse_dates=True)[REF_COL] if f.exists() else None
    PR = {}
    for split, key in (("dev_oof", "oof"), ("final", "final")):
        ix = r_all[key].index
        D = pd.DataFrame({"actual": y.loc[ix], "filled": filled.loc[ix],
                          "persistence": d["naive"]["naive_persistence"].loc[ix],
                          "lgbm_all": r_all[key], "lgbm_skip_filled": r_skp[key].reindex(ix)})
        if ref[split] is not None:
            D["final_model_32"] = ref[split].reindex(ix)
        PR[split] = D.dropna()
    for split, D in PR.items():
        real = ~D.filled
        for col in [k for k in D.columns if k not in ("actual", "filled")]:
            a, r = C.metrics(D.actual, D[col]), C.metrics(D.actual[real], D[col][real])
            fl = rmse(D.actual[D.filled], D[col][D.filled]) if D.filled.any() else np.nan
            rows.append({"config": name, "split": split, "model": col, "RMSE_all": a["RMSE"], "RMSE_real": r["RMSE"],
                         "RMSE_filled_only": fl, "change_pct": 100 * (r["RMSE"] / a["RMSE"] - 1),
                         "CVRMSE_real": r["CVRMSE_pct"], "NRMSE_real": r["NRMSE_pct"]})
            if col.startswith("lgbm"):
                C.log_result(__file__, name, col, f"{split}_real", D.actual[real], D[col][real], notes="scored on real (unfilled) targets")
    T = pd.DataFrame([r for r in rows if r["config"] == name])
    say(f"\n[{name}] PART A  RMSE (kW): all target rows vs real rows only (filled = the filled rows alone)")
    say(T.set_index(["split", "model"])[["RMSE_all", "RMSE_real", "RMSE_filled_only", "change_pct"]].round(4).to_string())

    Dd, Df = PR["dev_oof"], PR["final"]
    rd, rf = ~Dd.filled, ~Df.filled
    dv = 100 * (rmse(Dd.actual[rd], Dd.lgbm_skip_filled[rd]) / rmse(Dd.actual[rd], Dd.lgbm_all[rd]) - 1)
    bt = C.block_bootstrap(Df.actual[rf], Df.lgbm_skip_filled[rf], Df.lgbm_all[rf], block=c["spd"], n_boot=N_BOOT)
    verdict = "BETTER" if (dv < -WIN_PCT and bt["ci_high"] < 0) else ("clearly WORSE" if bt["ci_low"] > 0 else "no clear gain")
    say(f"[{name}] PART B  skip filled vs train on all (real rows): dev_oof {dv:+.2f}% | final {bt['change_pct']:+.2f}%  "
        f"95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}  -> {verdict}")
    rows.append({"config": name, "split": "B_compare", "model": "skip_vs_all", "change_pct": bt["change_pct"],
                 "dev_oof_pct": dv, "ci_low": bt["ci_low"], "ci_high": bt["ci_high"], "verdict": verdict})
    say(f"   [{name}] done in {time.time() - t0:.0f} s\n")

S = pd.DataFrame(rows)
S.to_csv(OUT / "scores.csv", index=False)
pd.DataFrame(share_rows).to_csv(OUT / "filled_share.csv", index=False)

A = S[(S.split == "final") & S.RMSE_all.notna()]
fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5.5 * len(CONFIGS), 4), squeeze=False)
for a, name in zip(ax[0], CONFIGS):
    k = A[A.config == name]
    x = np.arange(len(k))
    a.bar(x - 0.2, k.RMSE_all, 0.4, label="all targets", color="#9AA8B8")
    a.bar(x + 0.2, k.RMSE_real, 0.4, label="real targets only", color="#1E7F6A")
    a.set_xticks(x); a.set_xticklabels(k.model, rotation=30, ha="right", fontsize=8)
    a.set_title(f"{name}: final test RMSE (kW)"); a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "01_all_vs_real.png", dpi=DPI)
plt.show() if SHOW_PLOTS else plt.close(fig)

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated", flush=True)
