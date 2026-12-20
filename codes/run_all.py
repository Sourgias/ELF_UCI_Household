# -*- coding: utf-8 -*-
"""
run_all.py  --  ONE button.  Open this file in Spyder and press Run (F5).

What it does, by itself, in this order, for every configuration in CONFIGS:
    1. MODE=dev    (tuning / selection on the development set; the test set is not touched)
    2. MODE=final  (frozen selection, test set evaluated ONCE)       <- only if dev finished without errors
Configurations that already have their final test evaluated are SKIPPED (set FORCE = True to redo them).
At the end it prints one summary table with all configurations side by side and saves it as summary_all_configs.csv.

Put this file in the SAME folder as bottom_up_final_v2.py (the folder where the cache .json files live).
Each step runs in a fresh Python process, so nothing piles up in memory and plots are saved as PNG files
(they are not shown on screen, so nothing blocks waiting for you to close a window).
Full logs of every step are written to the logs/ folder.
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
import pandas as pd

# ------------------------------------------------------------------ settings you may edit
MAIN_SCRIPT = "bottom_up_final_v2.py"          # change here if you renamed the main script (e.g. bottom_up_final_v3.py)
CONFIGS = [                                    # (FREQ_MIN, HORIZON)   (2026-12-01: all four are done -> they are skipped)
    (60, 1),    # 60-min resolution, next hour
    (15, 1),    # 15-min resolution, next 15 min
    (15, 4),    # 15-min resolution, 60 min ahead
    (30, 2),    # 30-min resolution, 60 min ahead
]
FORCE = False                                  # True = redo ALL configurations whose final test was already evaluated
REDO_CONFIGS = []    # (2026-12-01: was [(15, 4)], that re-run is done)  # technical re-run of these configurations only (e.g. after a code fix); the
                                               # frozen selection is re-made in dev first. Empty the list [] once it has been done.
# ----------------------------------------------------------------------------------------

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:                              # when pasted into a console
    HERE = os.getcwd()
CODE_DIR = HERE                                # (2026-12-01) the scripts live in codes\ ...
HERE = str(P.RUNS_DIR)                         # ... and all run inputs/outputs + logs\ live in results\runs
os.makedirs(HERE, exist_ok=True)
MAIN = os.path.join(CODE_DIR, MAIN_SCRIPT)
if not os.path.exists(MAIN):
    cands = [os.path.basename(p) for p in glob.glob(os.path.join(CODE_DIR, "bottom_up_final*.py"))]
    raise SystemExit(f"Cannot find {MAIN_SCRIPT} next to run_all.py.\nScripts found in this folder: {cands or 'none'}\n"
                     f"Put the main script in the same folder, or change MAIN_SCRIPT at the top of this file.")
if "n_tr = split_idx - GAP" not in open(MAIN, encoding="utf-8").read():
    raise SystemExit(f"{MAIN_SCRIPT} is an OLD version (it has no train/test purge fix).\n"
                     f"Replace it with the latest bottom_up_final_v2.py and run again. Nothing was started.")
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)


def tag(freq, hor):
    return f"{freq}min_h{hor}"


def run_step(freq, hor, mode, allow_rerun=False):
    env = dict(os.environ, FREQ_MIN=str(freq), HORIZON=str(hor), MODE=mode, MPLBACKEND="Agg",
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    if FORCE or allow_rerun:
        env["ALLOW_RERUN"] = "1"
    log_path = os.path.join(HERE, "logs", f"{tag(freq, hor)}_{mode}.log")
    t0 = time.time()
    print(f"\n{'#' * 100}\n# {tag(freq, hor)}  |  {mode.upper()}   (log: {log_path})\n{'#' * 100}", flush=True)
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, "-u", MAIN], cwd=HERE, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
        p.wait()
    print(f"\n[run_all] {tag(freq, hor)} {mode}: exit code {p.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return p.returncode


T0 = time.time()
status = {}
for freq, hor in CONFIGS:
    t = tag(freq, hor)
    flag = os.path.join(HERE, f"final_test_done_{t}.flag")
    redo = (freq, hor) in REDO_CONFIGS
    if redo:
        print(f"\n[run_all] {t}: technical RE-RUN requested (REDO_CONFIGS)", flush=True)
    if os.path.exists(flag) and not FORCE and not redo:
        print(f"\n[run_all] {t}: final test already evaluated -> skipped (FORCE = True to redo)", flush=True)
        status[t] = "skipped (already done)"
        continue
    if run_step(freq, hor, "dev", redo) != 0:
        status[t] = "FAILED in dev"
        print(f"\n[run_all] {t}: dev failed -> final NOT run for this configuration. See the log in logs/.", flush=True)
        continue
    status[t] = "dev ok, final FAILED" if run_step(freq, hor, "final", redo) != 0 else "done"

# ------------------------------------------------------------------ summary of all configurations
print(f"\n{'=' * 100}\nSTATUS\n{'=' * 100}")
for k, v in status.items():
    print(f"  {k:<12} {v}")

KEY = ["BU final", "BU baseline", "Direct XGB + extras", "Direct XGB", "Ridge", "Linear regression", "Naive: persistence"]
cols = {}
for freq, hor in CONFIGS:
    f = os.path.join(HERE, f"final_total_results_{tag(freq, hor)}_final.csv")
    if os.path.exists(f):
        cols[tag(freq, hor)] = pd.read_csv(f, index_col=0)["RMSE"].reindex(KEY)
if cols:
    summ = pd.DataFrame(cols)
    gain = (summ.loc["BU final"] / summ.loc["Direct XGB"] - 1) * 100
    gain_x = (summ.loc["BU final"] / summ.loc["Direct XGB + extras"] - 1) * 100
    summ.loc["BU final vs Direct XGB (%)"] = gain
    summ.loc["BU final vs Direct+extras (%)"] = gain_x
    summ.to_csv(os.path.join(HERE, "summary_all_configs.csv"))
    pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print(f"\n{'=' * 100}\nFINAL TEST RMSE (kW), all configurations   (negative % = bottom-up is better)\n{'=' * 100}")
    print(summ.to_string())
    print("\nSaved: summary_all_configs.csv   |   per-run tables, bootstrap, seeds and PNG plots: final_*_<config>_<mode>.*")
else:
    print("\nNo final results found yet.")
print(f"\n[run_all] total time {(time.time() - T0) / 60:.1f} min")
