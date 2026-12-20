# -*- coding: utf-8 -*-
"""
run_two_stage.py  --  ONE button.  Open in Spyder and press Run (F5).

Runs the TWO-STAGE model under the same protocol as the bottom-up experiments, for each configuration in CONFIGS:
    1. MODE=dev    (stage-1 OOF, stage-2 tuning and OOF on the development set; test set not touched)
    2. MODE=final  (design frozen by dev, test set evaluated ONCE)     <- only if dev finished without errors
and prints one table with Two-stage vs Bottom-up vs Direct side by side (saved as summary_two_stage.csv).

Put it in the SAME folder as two_stage_final.py, bottom_up_final_v2.py and the outputs of the bottom-up runs
(final_params_<TAG>.json, final_predictions_<TAG>_dev.csv / _final.csv, final_seed_variation_<TAG>_final.csv, final_test_done_<TAG>.flag):
the two-stage model reuses the sub-meter parameters and is compared with the SAME rows and the SAME predictions of BU final / Direct.

Expected time per configuration: about 15-25 min for dev (stage-2 tuning is the long part) and about 8-12 min for final (5 seeds).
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

# ------------------------------------------------------------------ settings you may edit
MAIN_SCRIPT = "two_stage_final.py"
CONFIGS = [                      # (FREQ_MIN, HORIZON)
    (30, 2),
]
FORCE = False                    # True = redo configurations whose two-stage final test was already evaluated
# ----------------------------------------------------------------------------------------

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
CODE_DIR = HERE                                # (2026-12-01) the scripts live in codes\ ...
HERE = str(P.RUNS_DIR)                         # ... and all run inputs/outputs + logs\ live in results\runs
os.makedirs(HERE, exist_ok=True)
MAIN = os.path.join(CODE_DIR, MAIN_SCRIPT)
QUICK = os.environ.get("QUICK") == "1"           # smoke test only
if not os.path.exists(MAIN):
    cands = [os.path.basename(p) for p in glob.glob(os.path.join(CODE_DIR, "two_stage*.py"))]
    raise SystemExit(f"Cannot find {MAIN_SCRIPT} next to run_two_stage.py. Scripts found here: {cands or 'none'}")
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)


def tag(freq, hor):
    return f"{freq}min_h{hor}" + ("_quick" if QUICK else "")


def prerequisites(freq, hor):
    t = tag(freq, hor)
    need = [f"final_params_{t}.json", f"final_predictions_{t}_dev.csv", f"final_predictions_{t}_final.csv",
            f"final_test_done_{t}.flag"]
    return [n for n in need if not os.path.exists(os.path.join(HERE, n))]


def run_step(freq, hor, mode, allow_rerun=False):
    env = dict(os.environ, FREQ_MIN=str(freq), HORIZON=str(hor), MODE=mode, MPLBACKEND="Agg",
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    if FORCE or allow_rerun:
        env["ALLOW_RERUN"] = "1"
    log_path = os.path.join(HERE, "logs", f"two_stage_{tag(freq, hor)}_{mode}.log")
    t0 = time.time()
    print(f"\n{'#' * 100}\n# two-stage {tag(freq, hor)}  |  {mode.upper()}   (log: {log_path})\n{'#' * 100}", flush=True)
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, "-u", MAIN], cwd=HERE, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
        p.wait()
    print(f"\n[run_two_stage] {tag(freq, hor)} {mode}: exit code {p.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return p.returncode


T0 = time.time()
status = {}
for freq, hor in CONFIGS:
    t = tag(freq, hor)
    miss = prerequisites(freq, hor)
    if miss:
        status[t] = "SKIPPED (missing bottom-up files: " + ", ".join(miss) + ")"
        print(f"\n[run_two_stage] {t}: missing files from the bottom-up run: {miss}. Run run_all.py first.", flush=True)
        continue
    flag = os.path.join(HERE, f"final_test_done_twostage_{t}.flag")
    if os.path.exists(flag) and not FORCE:
        print(f"\n[run_two_stage] {t}: two-stage final test already evaluated -> skipped (FORCE = True to redo)", flush=True)
        status[t] = "skipped (already done)"
        continue
    if run_step(freq, hor, "dev") != 0:
        status[t] = "FAILED in dev"
        continue
    status[t] = "done" if run_step(freq, hor, "final") == 0 else "dev ok, final FAILED"

print(f"\n{'=' * 100}\nSTATUS\n{'=' * 100}")
for k, v in status.items():
    print(f"  {k:<14} {v}")

# ------------------------------------------------------------------ summary of all configurations
KEY = ["Two-stage XGB + floor", "Two-stage XGB", "BU final", "BU baseline", "Direct XGB + extras", "Direct XGB", "Ridge",
       "Naive: persistence"]
cols, extra = {}, {}
for freq, hor in CONFIGS:
    t = tag(freq, hor)
    f = os.path.join(HERE, f"two_stage_results_{t}_final.csv")
    if not os.path.exists(f):
        continue
    r = pd.read_csv(f, index_col=0)
    cols[t] = r["RMSE"].reindex(KEY)
    e = {"Two-stage + floor vs BU final (%)": r.loc["Two-stage XGB + floor", "RMSE vs BU final %"],
         "Two-stage + floor vs Direct (%)": r.loc["Two-stage XGB + floor", "RMSE vs Direct %"],
         "BU final vs Direct (%)": (r.loc["BU final", "RMSE"] / r.loc["Direct XGB", "RMSE"] - 1) * 100}
    b = os.path.join(HERE, f"two_stage_bootstrap_vs_bu_final_{t}_final.csv")
    if os.path.exists(b):
        bt = pd.read_csv(b, index_col=0).loc["Two-stage XGB + floor"]
        e["CI low vs BU final (%)"] = bt["CI 2.5%"] / r.loc["BU final", "RMSE"] * 100
        e["CI high vs BU final (%)"] = bt["CI 97.5%"] / r.loc["BU final", "RMSE"] * 100
        e["CI excludes 0?"] = bt["CI excludes 0?"]
    s = os.path.join(HERE, f"two_stage_seeds_{t}_final.csv")
    if os.path.exists(s):
        sd = pd.read_csv(s, index_col=0)
        if "Two-stage - BU final" in sd:
            e["seeds: two-stage better than BU final"] = f"{int((sd['Two-stage - BU final'] < 0).sum())}/{len(sd)}"
            e["seed mean gain vs BU final (%)"] = sd["Two-stage - BU final"].mean() / sd["BU final RMSE"].mean() * 100
    extra[t] = pd.Series(e, dtype=object)

if cols:
    summ = pd.concat([pd.DataFrame(cols), pd.DataFrame(extra)])
    summ.to_csv(os.path.join(HERE, "summary_two_stage.csv"))
    pd.set_option("display.width", 200)
    print(f"\n{'=' * 100}\nFINAL TEST: TWO-STAGE vs BOTTOM-UP vs DIRECT (RMSE in kW; negative % = two-stage better)\n{'=' * 100}")
    print(summ.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\nSaved: summary_two_stage.csv   |   per-run tables: two_stage_*_<config>_<mode>.csv")
else:
    print("\nNo final two-stage results found yet.")
print(f"\n[run_two_stage] total time {(time.time() - T0) / 60:.1f} min")
