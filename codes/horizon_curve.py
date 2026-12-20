# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 01:26:06 2026

@author: User
"""

# -*- coding: utf-8 -*-
"""
horizon_curve.py  --  ONE button.  Open in Spyder and press Run (F5).

Question it answers: how does the advantage of bottom-up over direct forecasting change with the forecast horizon?
It uses the 15-min resolution and horizons H = 1, 2, 4, 8 steps (= 15, 30, 60, 120 minutes ahead).

What it does, by itself:
  1. For every horizon that has no final test result yet: runs MODE=dev, then MODE=final (same protocol as before:
     tuning/selection on the development set, test set evaluated once). Horizons that are already done (H=1 and H=4 from
     your earlier runs) are reused, NOT re-run.
  2. Reads the final test results of all horizons and makes
        horizon_curve.png   (left: test RMSE vs horizon; right: bottom-up gain vs direct, with bootstrap CI and seed spread)
        horizon_curve.csv   (all numbers behind the figure)

Put it in the SAME folder as bottom_up_final_v2.py (v2.2 or later).
Expected time: about 35-40 min per NEW horizon (H=2 and H=8 -> ~75 min in total), because each new horizon needs its own tuning.
Full logs of every step: logs/ folder.
"""

# --- paths (added 2026-12-01): project folders come from codes\paths.py (see README.md). Originals: archive\original_paths_2026-12-01\
import os as _os, sys as _sys
try:
    _CODE_DIR = _os.path.dirname(_os.path.abspath(__file__))
except NameError:                     # pasted into a console: run from the codes folder
    _CODE_DIR = _os.getcwd()
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)
import paths as P
# -------------------------------------------------------------------------------------------------------------------------
import os, sys, subprocess, time, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ settings you may edit
MAIN_SCRIPT = "bottom_up_final_v2.py"     # change if you renamed the main script
FREQ_MIN = 15                              # resolution used for the curve
HORIZONS = [1, 2, 4, 8]                    # steps ahead (x FREQ_MIN = minutes ahead)
RUN_MISSING = True                         # False = only make the figure from results that already exist
# ----------------------------------------------------------------------------------------

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
CODE_DIR = HERE                                # (2026-12-01) the scripts live in codes\ ...
HERE = str(P.RUNS_DIR)                         # ... and all run inputs/outputs + logs\ live in results\runs
os.makedirs(HERE, exist_ok=True)
MAIN = os.path.join(CODE_DIR, MAIN_SCRIPT)
if not os.path.exists(MAIN):
    cands = [os.path.basename(p) for p in glob.glob(os.path.join(CODE_DIR, "bottom_up_final*.py"))]
    raise SystemExit(f"Cannot find {MAIN_SCRIPT} next to horizon_curve.py. Scripts found here: {cands or 'none'}")
if "n_tr = split_idx - GAP" not in open(MAIN, encoding="utf-8").read():
    raise SystemExit(f"{MAIN_SCRIPT} is an OLD version (no train/test purge fix). Replace it with the latest one. Nothing was started.")
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)


def tag(h):
    return f"{FREQ_MIN}min_h{h}"


def fpath(kind, h):
    return os.path.join(HERE, f"final_{kind}_{tag(h)}_final.csv")


def done(h):
    return os.path.exists(fpath("total_results", h)) and os.path.exists(os.path.join(HERE, f"final_test_done_{tag(h)}.flag"))


def run_step(h, mode):
    env = dict(os.environ, FREQ_MIN=str(FREQ_MIN), HORIZON=str(h), MODE=mode, MPLBACKEND="Agg",
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    log_path = os.path.join(HERE, "logs", f"{tag(h)}_{mode}.log")
    t0 = time.time()
    print(f"\n{'#' * 100}\n# {tag(h)}  |  {mode.upper()}   (log: {log_path})\n{'#' * 100}", flush=True)
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, "-u", MAIN], cwd=HERE, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
        p.wait()
    print(f"\n[horizon_curve] {tag(h)} {mode}: exit code {p.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return p.returncode


T0 = time.time()
status = {}
for h in HORIZONS:
    if done(h):
        status[h] = "reused (already done)"
        continue
    if not RUN_MISSING:
        status[h] = "missing (RUN_MISSING = False)"
        continue
    if run_step(h, "dev") != 0:
        status[h] = "FAILED in dev"
        continue
    status[h] = "done" if run_step(h, "final") == 0 else "FAILED in final"

print(f"\n{'=' * 100}\nSTATUS\n{'=' * 100}")
for h, s in status.items():
    print(f"  H={h} ({h * FREQ_MIN} min ahead): {s}")

# ------------------------------------------------------------------ collect results
rows = []
for h in HORIZONS:
    if not os.path.exists(fpath("total_results", h)):
        continue
    tot = pd.read_csv(fpath("total_results", h), index_col=0)
    r = {"H": h, "minutes": h * FREQ_MIN,
         "BU final RMSE": tot.loc["BU final", "RMSE"], "Direct RMSE": tot.loc["Direct XGB", "RMSE"],
         "Ridge RMSE": tot.loc["Ridge", "RMSE"], "Persistence RMSE": tot.loc["Naive: persistence", "RMSE"],
         "BU final MAE": tot.loc["BU final", "MAE"], "Direct MAE": tot.loc["Direct XGB", "MAE"]}
    r["RMSE gain vs Direct (%)"] = (r["BU final RMSE"] / r["Direct RMSE"] - 1) * 100
    r["MAE gain vs Direct (%)"] = (r["BU final MAE"] / r["Direct MAE"] - 1) * 100
    if os.path.exists(fpath("bootstrap_vs_direct", h)):
        bt = pd.read_csv(fpath("bootstrap_vs_direct", h), index_col=0).loc["BU final"]
        r["CI low (%)"] = bt["CI 2.5%"] / r["Direct RMSE"] * 100
        r["CI high (%)"] = bt["CI 97.5%"] / r["Direct RMSE"] * 100
    if os.path.exists(fpath("seed_variation", h)):
        sd = pd.read_csv(fpath("seed_variation", h), index_col=0)
        r["seed mean gain (%)"] = sd["BU final - Direct"].mean() / sd["Direct RMSE"].mean() * 100
        r["seed sd of gain (%)"] = sd["BU final - Direct"].std() / sd["Direct RMSE"].mean() * 100
        r["seeds with BU better"] = f"{int((sd['BU final - Direct'] < 0).sum())}/{len(sd)}"
    rows.append(r)

if len(rows) < 2:
    raise SystemExit("Fewer than 2 horizons have final results, nothing to plot yet.")
res = pd.DataFrame(rows).set_index("H")
res.to_csv(os.path.join(HERE, "horizon_curve.csv"))
pd.set_option("display.width", 220); pd.set_option("display.float_format", lambda x: f"{x:.4f}")
print(f"\n{'=' * 100}\nHORIZON CURVE (test set, {FREQ_MIN}-min resolution)\n{'=' * 100}")
print(res.T.to_string())

# ------------------------------------------------------------------ figure (light background, colour-blind safe, paper-ready)
C_BU, C_DIR, C_RIDGE, C_PERS = "#0072B2", "#D55E00", "#009E73", "#7f7f7f"
x = res["minutes"].values.astype(float)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4))

a = ax[0]
a.plot(x, res["BU final RMSE"], "o-", color=C_BU, lw=2, label="Bottom-up (final)")
a.plot(x, res["Direct RMSE"], "s-", color=C_DIR, lw=2, label="Direct XGBoost")
a.plot(x, res["Ridge RMSE"], "^--", color=C_RIDGE, lw=1.6, label="Ridge")
a.plot(x, res["Persistence RMSE"], "d:", color=C_PERS, lw=1.6, label="Persistence")
a.set(xlabel="Forecast horizon (minutes ahead)", ylabel="Test RMSE (kW)", title="Error grows with the horizon")
a.legend(frameon=False)

b = ax[1]
b.axhline(0, color="black", lw=0.8)
if "CI low (%)" in res:
    g = res["RMSE gain vs Direct (%)"].values
    b.errorbar(x, g, yerr=[g - res["CI low (%)"].values, res["CI high (%)"].values - g], fmt="o-", color=C_BU, lw=2,
               capsize=4, label="BU vs Direct (point, 95% day-block bootstrap CI)")
else:
    b.plot(x, res["RMSE gain vs Direct (%)"], "o-", color=C_BU, lw=2, label="BU vs Direct")
if "seed mean gain (%)" in res:
    b.errorbar(x * 1.04, res["seed mean gain (%)"].values, yerr=res["seed sd of gain (%)"].values, fmt="s", color=C_DIR,
               capsize=3, label="mean ± sd over seeds")
for xi, gi in zip(x, res["RMSE gain vs Direct (%)"].values):
    b.annotate(f"{gi:.1f}%", (xi, gi), textcoords="offset points", xytext=(-14, 0), ha="right", va="center", fontsize=9.5,
               color=C_BU, fontweight="bold")
b.set(xlabel="Forecast horizon (minutes ahead)", ylabel="RMSE change vs Direct (%)  [negative = bottom-up better]",
      title="Bottom-up advantage vs horizon")
b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9, ncol=1)

for a_ in ax:
    a_.set_xscale("log", base=2)
    a_.set_xlim(x.min() / 1.35, x.max() * 1.35)
    a_.set_xticks(x); a_.set_xticklabels([f"{int(v)}" for v in x]); a_.minorticks_off()
    a_.grid(alpha=0.25)
    for s in ("top", "right"):
        a_.spines[s].set_visible(False)
plt.tight_layout()
out = os.path.join(HERE, "horizon_curve.png")
fig.savefig(out, dpi=200)
print(f"\nSaved: {out}\n       {os.path.join(HERE, 'horizon_curve.csv')}\n[horizon_curve] total time {(time.time() - T0) / 60:.1f} min")