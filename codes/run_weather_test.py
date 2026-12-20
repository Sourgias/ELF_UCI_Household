# -*- coding: utf-8 -*-
"""
run_weather_test.py  --  ONE button.  Open in Spyder and press Run (F5).

QUESTION: does observed weather help? Tested inside the TWO-STAGE model (the three sub-meter models and the total model all receive the 5 weather
variables) and in a Direct XGB, for the 15-min next step, the 15-min step 4 (60 min ahead) and the 60-min next hour.

For every configuration in CONFIGS, in this order:
    1. two-stage WITHOUT weather: dev, then final          (skipped if its final test was already evaluated: your earlier runs count)
    2. two-stage WITH weather   : dev, then final          (outputs carry the suffix _wx; nothing of the no-weather files is changed)
    3. comparison weather vs no weather on the SAME rows with a paired day-block bootstrap, first on dev (OOF), then on the final test.
The comparison "with versus without weather" is declared BEFORE the test set is looked at: both versions are evaluated once on the test.
Decide from the DEV comparison; the test comparison is the confirmation, not a second selection.

Weather enters as observed values at prediction time (the last known hour held until the next one, no look-ahead). It is NOT a forecast of the target hour.
The sub-meter and Direct hyper-parameters are the ones found without weather (no new tuning); only the stage-2 model of the two-stage chain is re-tuned.

STAGE = "dev"  -> run only dev for both versions and print the dev comparison (about 25-45 min per configuration); STAGE = "all" -> also the finals.
Needs, in the SAME folder: two_stage_final.py, bottom_up_final_v2.py outputs of every configuration (final_params_<TAG>.json, final_predictions_<TAG>_dev/_final.csv,
final_test_done_<TAG>.flag) and the weather file (WEATHER_DATA). Logs: logs/ folder. Results: weather_effect_<set>.csv and weather_effect_report.txt
(also copied to ELF_REPORTS).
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
import os, sys, subprocess, time, shutil
import numpy as np
import pandas as pd

CONFIGS = [(15, 1), (15, 4), (60, 1)]            # (FREQ_MIN, HORIZON)
STAGE = os.environ.get("STAGE", "compare").lower()  # "dev" or "all"
if os.environ.get("CONFIGS"):
    CONFIGS = [tuple(int(v) for v in c.split(":")) for c in os.environ["CONFIGS"].split(",")]
MAIN = "two_stage_final.py"
N_BOOT, SEED = 1000, 42
REPORT_DIR = os.environ.get("ELF_REPORTS", str(P.REPORTS_DIR))
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
CODE_DIR = HERE                                # (2026-12-01) the scripts live in codes\ ...
HERE = str(P.RUNS_DIR)                         # ... and all run inputs/outputs + logs\ live in results\runs
os.makedirs(HERE, exist_ok=True)
QUICK = os.environ.get("QUICK") == "1"
if not os.path.exists(os.path.join(CODE_DIR, MAIN)):
    raise SystemExit(f"{MAIN} must be next to run_weather_test.py")
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
LINES = []


def out(s=""):
    print(s, flush=True)
    LINES.append(str(s))


def tag(f, h):
    return f"{f}min_h{h}" + ("_quick" if QUICK else "")


def run_step(f, h, mode, wx):
    env = dict(os.environ, FREQ_MIN=str(f), HORIZON=str(h), MODE=mode, WEATHER="1" if wx else "0", MPLBACKEND="Agg",
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    name = f"two_stage_{tag(f, h)}{'_wx' if wx else ''}_{mode}"
    log_path = os.path.join(HERE, "logs", name + ".log")
    t0 = time.time()
    print(f"\n{'#' * 100}\n# {name}   (log: {log_path})\n{'#' * 100}", flush=True)
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, "-u", os.path.join(CODE_DIR, MAIN)], cwd=HERE, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
        p.wait()
    print(f"\n[run_weather_test] {name}: exit code {p.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return p.returncode


def prerequisites(f, h):
    t = tag(f, h)
    need = [f"final_params_{t}.json", f"final_predictions_{t}_dev.csv", f"final_predictions_{t}_final.csv", f"final_test_done_{t}.flag"]
    return [n for n in need if not os.path.exists(os.path.join(HERE, n))]


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def compare(f, h, mode):
    """weather vs no weather on the same rows. Returns list of result dicts (or [])."""
    t = tag(f, h)
    a = os.path.join(HERE, f"two_stage_predictions_{t}_{mode}.csv")
    b = os.path.join(HERE, f"two_stage_predictions_{t}_wx_{mode}.csv")
    if not (os.path.exists(a) and os.path.exists(b)):
        return []
    A, B = pd.read_csv(a, index_col=0, parse_dates=True), pd.read_csv(b, index_col=0, parse_dates=True)
    idx = A.index.intersection(B.index)
    A, B = A.loc[idx], B.loc[idx]
    y = A["actual"].values
    assert np.allclose(y, B["actual"].values, atol=1e-6), "targets differ between the two runs"
    tgt = idx + pd.Timedelta(minutes=f * h)
    days = pd.factorize(tgt.normalize())[0]
    D = days.max() + 1
    cnt = np.bincount(days).astype(float)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, D, (N_BOOT, D))
    pairs = [("Two-stage XGB + floor", A["Two-stage XGB + floor"].values, B["Two-stage XGB + floor"].values),
             ("Two-stage XGB (no floor)", A["Two-stage XGB"].values, B["Two-stage XGB"].values)]
    if "Direct XGB + weather" in B.columns and "Direct XGB" in A.columns:
        pairs.append(("Direct XGB", A["Direct XGB"].values, B["Direct XGB + weather"].values))
    res = []
    for nm, pa, pb in pairs:
        ea = np.bincount(days, weights=(pa - y) ** 2, minlength=D)
        eb = np.bincount(days, weights=(pb - y) ** 2, minlength=D)
        ra = np.sqrt(ea[draws].sum(1) / cnt[draws].sum(1))
        rb = np.sqrt(eb[draws].sum(1) / cnt[draws].sum(1))
        lo, hi = np.percentile((rb / ra - 1) * 100, [2.5, 97.5])
        pt = (rmse(y, pb) / rmse(y, pa) - 1) * 100
        res.append({"config": t, "set": "test" if mode == "final" else "dev (OOF)", "model": nm, "rows": len(y), "RMSE no weather": rmse(y, pa),
                    "RMSE weather": rmse(y, pb), "change %": pt, "CI low %": lo, "CI high %": hi,
                    "CI excludes 0": "yes" if (lo > 0 or hi < 0) else "no", "MAE no weather": float(np.mean(np.abs(pa - y))),
                    "MAE weather": float(np.mean(np.abs(pb - y)))})
    return res


def show(rows, title):
    if not rows:
        return
    out(f"\n{'=' * 100}\n{title}\n{'=' * 100}")
    d = pd.DataFrame(rows)
    out(d.drop(columns=["set"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    out("negative change = weather better. CI = paired block bootstrap over whole days (sampling variability of the evaluation days only; no correction for multiple comparisons).")


T0 = time.time()
status = {}
for f, h in CONFIGS:
    t = tag(f, h)
    miss = prerequisites(f, h)
    if miss:
        status[t] = "SKIPPED (missing bottom-up files: " + ", ".join(miss) + ")"
        print(f"\n[run_weather_test] {t}: missing {miss}. Run run_all.py for this configuration first.", flush=True)
        continue
    if not os.path.exists(os.path.join(HERE, f"final_test_done_twostage_{t}.flag")):
        if run_step(f, h, "dev", False) != 0 or run_step(f, h, "final", False) != 0:
            status[t] = "FAILED (two-stage without weather)"
            continue
    if run_step(f, h, "dev", True) != 0:
        status[t] = "FAILED (weather dev)"
        continue
    show(compare(f, h, "dev"), f"{t}: WEATHER vs NO WEATHER on the development rows (out-of-fold) - the basis for the decision")
    if STAGE != "all":
        status[t] = "dev done (STAGE=dev)"
        continue
    if os.path.exists(os.path.join(HERE, f"final_test_done_twostage_{t}_wx.flag")):
        status[t] = "final already evaluated"
    else:
        status[t] = "done" if run_step(f, h, "final", True) == 0 else "weather final FAILED"
    show(compare(f, h, "final"), f"{t}: WEATHER vs NO WEATHER on the FINAL TEST (confirmation of the dev comparison)")

out(f"\n{'=' * 100}\nSTATUS\n{'=' * 100}")
for k, v in status.items():
    out(f"  {k:<16} {v}")
allrows = []
for f, h in CONFIGS:
    for mode in ("dev", "final"):
        allrows += compare(f, h, mode)
if allrows:
    R = pd.DataFrame(allrows)
    R.to_csv(os.path.join(HERE, "weather_effect_results.csv"), index=False)
    out(f"\n{'=' * 100}\nSUMMARY (all configurations)\n{'=' * 100}")
    out(R.drop(columns=["MAE no weather", "MAE weather"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    out("\nHow to read: a CI that excludes 0 on BOTH dev and test with the same sign is a consistent effect; if only one of them excludes 0, or the signs differ, "
        "call it unclear. Look at the size too: a change of -0.3% is statistically visible but practically irrelevant.")
txt = os.path.join(HERE, "weather_effect_report.txt")
with open(txt, "w", encoding="utf-8") as fh:
    fh.write("\n".join(LINES))
try:
    os.makedirs(REPORT_DIR, exist_ok=True)
    shutil.copy(txt, REPORT_DIR)
    if allrows:
        shutil.copy(os.path.join(HERE, "weather_effect_results.csv"), REPORT_DIR)
except OSError:
    pass
print(f"\n[run_weather_test] total time {(time.time() - T0) / 60:.1f} min")
