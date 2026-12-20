# -*- coding: utf-8 -*-
"""
clean_test_check.py  --  open in Spyder and press Run (F5).  No training, takes about a minute.

QUESTION: ~3% of the final test period consists of minutes the pipeline INVENTED (forward-filled data-logger outages of several days).
Do the conclusions (BU final < Two-stage < Direct) survive when those rows are removed from the evaluation?

It re-scores the predictions you already have (two_stage_predictions_<TAG>_final.csv; if that does not exist yet for a configuration,
final_predictions_<TAG>_final.csv) on three row sets:
    ALL   : every test row, exactly as published (sanity check: must reproduce the published RMSE)
    A     : drop rows whose TARGET bin contains at least one filled minute
    B     : like A, and also drop rows whose last CONTEXT_HOURS hours of input contain a filled minute (stricter)
and repeats the paired block bootstrap for the three headline comparisons on each row set.

Put it in the folder that holds the prediction CSVs (default: ...\\ELF FINAL\\codes); outputs go to ...\\ELF FINAL\\reports. Needs only numpy and pandas.
Outputs: clean_test_check_models.csv, clean_test_check_pairs.csv, clean_test_check.txt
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
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_PATH = os.environ.get("POWER_DATA", str(P.POWER_FILE))
REMOVED_MONTHS = ["2006-12", "2008-08", "2010-11"]
CONFIGS = [(15, 1), (15, 4), (60, 1)]                  # (FREQ_MIN, HORIZON); configurations without prediction files are skipped
if os.environ.get("CHECK_CONFIGS"):                    # e.g. CHECK_CONFIGS="15:1" (used for testing)
    CONFIGS = [tuple(int(v) for v in c.split(":")) for c in os.environ["CHECK_CONFIGS"].split(",")]
CONTEXT_HOURS = 24
N_BOOT = 1000
SEED = 42
KEY = ["Two-stage XGB + floor", "BU final", "BU baseline", "Direct XGB", "Direct XGB + extras", "Ridge", "Naive: persistence"]
PAIRS = [("BU final", "Direct XGB"), ("Two-stage XGB + floor", "BU final"), ("Two-stage XGB + floor", "Direct XGB")]

# Folder that holds the prediction CSVs (the bottom_up outputs). The script also looks next to itself and in the working directory.
PRED_DIR = os.environ.get("PRED_DIR", str(P.RUNS_DIR))
REPORT_DIR = os.environ.get("ELF_REPORTS", str(P.REPORTS_DIR))   # where the outputs are written
try:
    _SELF = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SELF = os.getcwd()
HERE = next((d for d in (PRED_DIR, _SELF, os.getcwd())
             if os.path.isdir(d) and any(os.path.exists(os.path.join(d, f"{pre}_predictions_{f}min_h{h}_final.csv"))
                                         for f, h in CONFIGS for pre in ("two_stage", "final"))), _SELF)
try:
    os.makedirs(REPORT_DIR, exist_ok=True)
except OSError:
    REPORT_DIR = HERE
print(f"Looking for prediction files in: {HERE}")
print(f"Outputs will be written to: {REPORT_DIR}")
LINES = []


def out(s=""):
    print(s, flush=True)
    LINES.append(str(s))


# ---------------------------------------------------------------- which minutes were invented
out(f"Loading {DATA_PATH}")
raw = pd.read_csv(DATA_PATH, sep=";", na_values=["?", "NaN", ""], low_memory=False)
raw.index = pd.to_datetime(raw.pop("Date") + " " + raw.pop("Time"), format="%d/%m/%Y %H:%M:%S")
raw = raw.apply(pd.to_numeric, errors="coerce")
raw = raw[~raw.index.strftime("%Y-%m").isin(REMOVED_MONTHS)]
filled_min = raw.isna().any(axis=1).astype(np.int8)    # 1 = this minute is NaN in the raw file and gets forward-filled
out(f"Raw minutes: {len(raw):,} | filled (NaN in raw): {int(filled_min.sum()):,} ({filled_min.mean() * 100:.2f}%)")
del raw


def rmse(y, p):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(p - y)))


def pair_bootstrap(P, y, keep, days, rng):
    """Paired day-block bootstrap on the kept rows: resample whole days, RMSE ratio a/b - 1 (%), 95% percentile CI."""
    idx = np.flatnonzero(keep)
    ud, inv = np.unique(days[idx], return_inverse=True)
    D = len(ud)
    cols = list(P.columns)
    err2 = np.zeros((D, len(cols)))
    for j, c in enumerate(cols):
        err2[:, j] = np.bincount(inv, weights=(P[c].values[idx] - y[idx]) ** 2, minlength=D)
    cnt = np.bincount(inv, minlength=D).astype(float)
    draws = rng.integers(0, D, (N_BOOT, D))
    R = np.sqrt(err2[draws].sum(axis=1) / cnt[draws].sum(axis=1)[:, None])
    res = {}
    for a, b in PAIRS:
        if a in cols and b in cols:
            ratio = (R[:, cols.index(a)] / R[:, cols.index(b)] - 1) * 100
            lo, hi = np.percentile(ratio, [2.5, 97.5])
            point = (rmse(y[idx], P[a].values[idx]) / rmse(y[idx], P[b].values[idx]) - 1) * 100
            res[(a, b)] = (point, lo, hi, "yes" if (lo > 0 or hi < 0) else "no")
    return res, D


model_rows, pair_rows, verdicts = [], [], []
for freq, hor in CONFIGS:
    tag = f"{freq}min_h{hor}"
    cand = [f"two_stage_predictions_{tag}_final.csv", f"final_predictions_{tag}_final.csv"]
    fpath = next((os.path.join(HERE, c) for c in cand if os.path.exists(os.path.join(HERE, c))), None)
    out("\n" + "#" * 100 + f"\n# {tag}  (resolution {freq} min, horizon {hor} step = {freq * hor} min)\n" + "#" * 100)
    if fpath is None:
        out(f"No prediction file found ({cand[0]} / {cand[1]}): skipped.")
        continue
    out(f"Predictions: {os.path.basename(fpath)}")
    P = pd.read_csv(fpath, index_col=0, parse_dates=True)
    y = P.pop("actual").values
    t = P.index
    # filled flag per bin (bin label = bin start); the row at time t has its TARGET in bin t + horizon*freq
    fb = filled_min.resample(f"{freq}min").max()
    grid = pd.date_range(fb.index.min(), fb.index.max(), freq=f"{freq}min")
    fb = fb.reindex(grid).fillna(0)
    ctx = fb.rolling(int(CONTEXT_HOURS * 60 / freq) + 1, min_periods=1).max()
    tgt_t = t + pd.Timedelta(minutes=freq * hor)
    tgt_f = fb.reindex(tgt_t).fillna(0).values.astype(bool)
    ctx_f = ctx.reindex(t).fillna(0).values.astype(bool)
    days = pd.factorize(tgt_t.normalize())[0]
    sets = {"ALL": np.ones(len(t), dtype=bool), "A (target clean)": ~tgt_f, "B (target+input clean)": ~(tgt_f | ctx_f)}
    n = len(t)
    out(f"Test rows: {n:,} | excluded in A: {int(tgt_f.sum()):,} ({tgt_f.mean() * 100:.2f}%) | excluded in B: {int((tgt_f | ctx_f).sum()):,} ({(tgt_f | ctx_f).mean() * 100:.2f}%)")

    # sanity check against the published numbers
    for pub in (f"two_stage_results_{tag}_final.csv", f"final_total_results_{tag}_final.csv"):
        pp = os.path.join(HERE, pub)
        if os.path.exists(pp):
            r = pd.read_csv(pp, index_col=0)["RMSE"]
            diffs = [abs(rmse(y, P[m].values) - r[m]) for m in P.columns if m in r.index]
            out(f"Check vs {pub}: max |RMSE difference| over {len(diffs)} models = {max(diffs):.2e}  ->  {'OK' if max(diffs) < 1e-6 else 'MISMATCH (are the rows the same?)'}")
            break

    models = [m for m in KEY if m in P.columns]
    tbl = pd.DataFrame(index=models)
    for name, keep in sets.items():
        tbl[f"RMSE {name}"] = [rmse(y[keep], P[m].values[keep]) for m in models]
    drop = ~sets["B (target+input clean)"]
    tbl["RMSE on excluded rows only (B)"] = [rmse(y[drop], P[m].values[drop]) if drop.any() else np.nan for m in models]
    tbl["MAE ALL"] = [mae(y, P[m].values) for m in models]
    tbl["MAE A"] = [mae(y[sets["A (target clean)"]], P[m].values[sets["A (target clean)"]]) for m in models]
    pd.set_option("display.width", 220)
    out("\nRMSE (kW) on the three row sets, and on the excluded rows only:")
    out(tbl.to_string(float_format=lambda v: f"{v:.4f}"))
    for m in models:
        model_rows.append({"config": tag, "model": m, **tbl.loc[m].to_dict()})

    rng = np.random.default_rng(SEED)
    out(f"\nPaired block bootstrap ({N_BOOT} resamples of whole days), RMSE change a vs b in % (negative = a better):")
    per_set = {}
    for name, keep in sets.items():
        res, D = pair_bootstrap(P, y, keep, days, rng)
        per_set[name] = res
        out(f"  [{name}] days used: {D}")
        for (a, b), (pt, lo, hi, sig) in res.items():
            out(f"     {a} vs {b}: {pt:+.2f}%   95% CI [{lo:+.2f}%, {hi:+.2f}%]   CI excludes 0: {sig}")
            pair_rows.append({"config": tag, "row set": name, "a": a, "b": b, "RMSE change %": pt, "CI low %": lo, "CI high %": hi, "CI excludes 0": sig})
    for pr in PAIRS:
        if all(pr in per_set[s] for s in sets):
            sg = {s: (np.sign(per_set[s][pr][0]), per_set[s][pr][3]) for s in sets}
            same = len(set(sg.values())) == 1
            verdicts.append(f"{tag} | {pr[0]} vs {pr[1]}: " + ("UNCHANGED (same sign and same significance on ALL, A and B)" if same else
                            "CHANGED -> " + "; ".join(f"{s}: {per_set[s][pr][0]:+.2f}% (CI excludes 0: {per_set[s][pr][3]})" for s in sets)))

out("\n" + "=" * 100 + "\nVERDICT (copy this block back to Claude)\n" + "=" * 100)
for v in verdicts:
    out(v)
if not verdicts:
    out("No configuration could be evaluated: check that the prediction CSVs are in the same folder as this script.")
out("\nHow to read CHANGED: look at the point estimates first. If they hardly move and only 'CI excludes 0' flips, the cause is fewer days\n"
    "(wider CI), not a different ordering. A real change is a different sign or a clearly different size.")
out("\nNote: the bootstrap here resamples calendar days; it is close to, but not identical with, the sliding 1-day-window bootstrap of the main scripts,\n"
    "so the ALL row set can differ slightly from the published CI. Compare ALL, A and B with each other, not with the published table.")

if model_rows:
    pd.DataFrame(model_rows).to_csv(os.path.join(REPORT_DIR, "clean_test_check_models.csv"), index=False)
    pd.DataFrame(pair_rows).to_csv(os.path.join(REPORT_DIR, "clean_test_check_pairs.csv"), index=False)
with open(os.path.join(REPORT_DIR, "clean_test_check.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LINES))
print("\nSaved: clean_test_check_models.csv, clean_test_check_pairs.csv, clean_test_check.txt")
