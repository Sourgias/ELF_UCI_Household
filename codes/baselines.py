# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 16:53:53 2026

@author: User
"""

# -*- coding: utf-8 -*-
"""
baselines.py  --  open in Spyder and press Run (F5).  No XGBoost, no tuning; takes a few minutes (it reads the 2M-row file once).

QUESTION: how good are simple rules that need no machine learning, for every configuration (15 min x 1, 15 min x 4, 30 min x 2, 60 min x 1)?
Every model result in the project only means something relative to these.

BASELINES (all for the total active power, kW, same target and same test rows as the models; see elf_report.py for the definition):
  1  Persistence                       value of the last known bin
  2  Same slot yesterday               the bin that is one day before the target bin
  3  Same slot last week               the bin that is seven days before the target bin
  4  Mean of the last 4 same weekdays  average of the target slot 7, 14, 21, 28 days back
  5  Profile: slot of week             mean target of the development period for this weekday and time of day (dev rows only)
  6  Profile: weekday/weekend          same, but only weekday-versus-weekend and time of day
  7  OLS blend                         least squares on persistence + profile + mean of last 4 weeks, fitted on the DEVELOPMENT rows only (3 coefficients + constant)
Only baselines 5-7 use the development rows, and never the test rows. The best baseline is picked on the test RMSE, which is the strongest and therefore
most conservative opponent for the models.

If the prediction CSVs of the models are found, the script also prints, per configuration: skill score of every model versus persistence and versus the best baseline,
and a paired day-block bootstrap CI (model versus best baseline, best baseline versus persistence).
    skill = 1 - RMSE(model) / RMSE(reference)     (0 = no better, 1 = perfect, negative = worse)

Outputs:  reports folder: baselines_report.txt, baselines_results.csv      plots folder: baselines_*.png
Needs elf_report.py in the same folder (it provides the preprocessing). Settings via environment variables:
  POWER_DATA, PRED_DIR, ELF_REPORTS, ELF_PLOTS, CONFIGS="15:1,15:4,30:2,60:1"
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
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    _SELF = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SELF = os.getcwd()
sys.path.insert(0, _SELF)
try:
    import elf_report as E
except ImportError:
    raise SystemExit("elf_report.py must be in the same folder as baselines.py (it provides the preprocessing).")

REPORT_DIR = os.environ.get("ELF_REPORTS", str(P.REPORTS_DIR))
PLOT_DIR = os.environ.get("ELF_PLOTS", str(P.PLOTS_DIR))
PRED_CANDIDATES = [os.environ.get("PRED_DIR", ""), E.PRED_DIR, str(P.RUNS_DIR), _SELF, os.getcwd()]
MODELS = ["BU final", "Two-stage XGB + floor", "Direct XGB"]
P_NAIVE = "Persistence"


def _ensure(d):
    try:
        os.makedirs(d, exist_ok=True)
        return d
    except OSError:
        fb = os.path.join(_SELF, os.path.basename(d.rstrip("\\/")) or "out")
        os.makedirs(fb, exist_ok=True)
        print(f"Cannot create {d}; using {fb}")
        return fb


REPORT_DIR, PLOT_DIR = _ensure(REPORT_DIR), _ensure(PLOT_DIR)
LINES = []


def out(s=""):
    print(s, flush=True)
    LINES.append(str(s))


def head(t, ch="="):
    out("\n" + ch * 100 + f"\n{t}\n" + ch * 100)


def find_preds(tag):
    for d in PRED_CANDIDATES:
        if not d or not os.path.isdir(d):
            continue
        for nm in (f"two_stage_predictions_{tag}_final.csv", f"final_predictions_{tag}_final.csv"):
            p = os.path.join(d, nm)
            if os.path.exists(p):
                return p
    return None


def baselines(ds):
    """All baselines for every row of the final table (index = row time t, target bin starts at t + horizon*freq)."""
    f, freq, hor, SPD = ds["final"], ds["freq"], ds["horizon"], ds["SPD"]
    off = pd.Timedelta(minutes=freq * hor)
    ga = f["Global_active_power_mean"]
    pers = ga.copy()

    def back(days):
        return pd.Series(ga.reindex(f.index + off - pd.Timedelta(days=days)).values, index=f.index)

    miss = {}
    yest, w1 = back(1), back(7)
    w4 = pd.concat([back(7 * k) for k in (1, 2, 3, 4)], axis=1).mean(axis=1, skipna=True)
    B = pd.DataFrame(index=f.index)
    B[P_NAIVE] = pers
    for nm, s in (("Same slot yesterday", yest), ("Same slot last week", w1), ("Mean of last 4 same weekdays", w4)):
        miss[nm] = s.isna()
        B[nm] = s.fillna(pers)
    n_tr, split = ds["n_tr"], ds["split_idx"]
    y = f["target_active"]
    tt = f.index + off
    key_w = (tt.dayofweek * 1440 + tt.hour * 60 + tt.minute).values
    key_e = ((tt.dayofweek >= 5).astype(int) * 1440 + tt.hour * 60 + tt.minute).values
    ydev = y.iloc[:n_tr]
    pw = ydev.groupby(key_w[:n_tr]).mean()
    pe = ydev.groupby(key_e[:n_tr]).mean()
    B["Profile: slot of week"] = pd.Series(key_w, index=f.index).map(pw).fillna(ydev.mean())
    B["Profile: weekday/weekend"] = pd.Series(key_e, index=f.index).map(pe).fillna(ydev.mean())
    X = np.column_stack([B[P_NAIVE].values, B["Profile: slot of week"].values, B["Mean of last 4 same weekdays"].values, np.ones(len(B))])
    coef, *_ = np.linalg.lstsq(X[:n_tr], y.values[:n_tr], rcond=None)
    B["OLS blend"] = np.clip(X @ coef, 0, None)
    return B, miss, coef, key_w


def main():
    out(f"baselines.py | configurations {E.CONFIGS}")
    out(f"Loading {E.DATA_PATH}")
    df, filled, n_raw, _ = E.load_power()
    all_rows, week_data, prof_data = [], {}, {}
    for freq, hor in E.CONFIGS:
        tag = f"{freq}min_h{hor}"
        ds = E.build_dataset(df, freq, hor)
        f, n_tr, split = ds["final"], ds["n_tr"], ds["split_idx"]
        B, miss, coef, key_w = baselines(ds)
        y = f["target_active"].values
        off = pd.Timedelta(minutes=freq * hor)
        tt = f.index + off
        pos = np.arange(len(f))
        te = pos >= split
        dv = pos < n_tr
        head(f"{tag}: resolution {freq} min, horizon {hor} step(s) (target = mean power of the bin starting {freq * hor} min after the last known bin starts)", "#")
        out(f"development rows {int(dv.sum()):,} | final test rows {int(te.sum()):,} ({f.index[split]} to {f.index[-1]})")
        out("share of TEST rows where a look-back value was missing (time hole / start of data), replaced by persistence: "
            + " | ".join(f"{k}: {v.values[te].mean() * 100:.2f}%" for k, v in miss.items()))
        out(f"OLS blend coefficients (fitted on development rows): persistence {coef[0]:.3f}, profile {coef[1]:.3f}, last-4-weeks {coef[2]:.3f}, constant {coef[3]:.3f}")

        # attach models if present
        P = B.copy()
        mfile = find_preds(tag)
        models_here = []
        common = te.copy()
        if mfile:
            M = pd.read_csv(mfile, index_col=0, parse_dates=True)
            act = M.pop("actual")
            inter = f.index[te].intersection(M.index)
            if len(inter) != te.sum():
                out(f"WARNING: prediction file covers {len(inter):,} of {int(te.sum()):,} test rows; scoring only the common rows.")
            common = np.isin(f.index, inter)
            diff = float(np.abs(pd.Series(y, index=f.index)[inter].values - act.reindex(inter).values).max()) if len(inter) else np.nan
            out(f"models from {os.path.basename(mfile)}; max |target here - 'actual' there| on common rows = {diff:.2e} (must be ~0)")
            aligned = bool(len(inter)) and diff < 1e-6
            if not aligned:
                out("   -> the targets do not match, so the models are NOT scored here (rows are misaligned; run elf_report.py and check the CHECK line).")
            for m in MODELS:
                if aligned and m in M.columns:
                    P[m] = M[m].reindex(f.index)
                    models_here.append(m)
        else:
            out("No prediction file for this configuration: baselines only.")
        base_names = [c for c in B.columns]
        yc = y[common]
        rows = {}
        for c in base_names + models_here:
            rows[c] = E.metric_row(yc, P[c].values[common])
        T = pd.DataFrame(rows).T
        T["skill vs persistence"] = 1 - T["RMSE"] / T.loc[P_NAIVE, "RMSE"]
        best = T.loc[base_names, "RMSE"].idxmin()
        T["skill vs best baseline"] = 1 - T["RMSE"] / T.loc[best, "RMSE"]
        T = T.sort_values("RMSE")
        out(f"\nFINAL TEST (kW), sorted by RMSE. Best baseline (strongest opponent): {best}")
        out(E.fmt(T))
        for c in T.index:
            all_rows.append({"config": tag, "set": "test", "name": c, "type": "model" if c in models_here else "baseline", **T.loc[c].to_dict()})

        # development consistency of the baselines that need no fitting
        drows = {c: E.metric_row(y[dv], B[c].values[dv]) for c in base_names}
        D = pd.DataFrame(drows).T[["MAE", "RMSE", "R2"]].sort_values("RMSE")
        out("\nDEVELOPMENT rows (profiles and the OLS blend are in-sample here, the others involve no fitting):")
        out(E.fmt(D))
        out(f"ranking test: {list(T.loc[base_names].sort_values('RMSE').index)[:4]}")
        out(f"ranking dev : {list(D.index)[:4]}")

        # bootstrap
        if common.sum() > 100:
            rng = np.random.default_rng(E.SEED)
            days = pd.factorize(tt[common].normalize())[0]
            Pc = P.loc[common]
            pairs = [(best, P_NAIVE)] + [(m, best) for m in models_here] + [(m, P_NAIVE) for m in models_here]
            res = E.pair_bootstrap(Pc, yc, np.ones(int(common.sum()), bool), days, rng, pairs=pairs)
            out(f"\nPAIRED BLOCK BOOTSTRAP ({E.N_BOOT} resamples of whole days): RMSE change a vs b (negative = a better)")
            for (a, b), (pt, lo, hi, D_) in res.items():
                out(f"   {a} vs {b}: {pt:+.2f}%   CI [{lo:+.2f}%, {hi:+.2f}%]   excludes 0: {'yes' if (lo > 0 or hi < 0) else 'no'}")
                all_rows.append({"config": tag, "set": "bootstrap", "name": f"{a} vs {b}", "type": "pair", "RMSE": pt, "MAE": lo, "R2": hi})
        # hourly profile
        hr = tt.hour.values[common]
        cols = [P_NAIVE, best] + [m for m in models_here if m in ("BU final", "Direct XGB")]
        hp = pd.DataFrame({c: [E.rmse(yc[hr == h], P[c].values[common][hr == h]) for h in range(24)] for c in dict.fromkeys(cols)})
        hp.index.name = "hour of target"
        out("\nHOURLY RMSE (kW) by hour of the target bin:")
        out(E.fmt(hp, 3))
        prof_data[tag] = (hp, best, T, models_here)
        # data for the week plot
        wk_start = (f.index[split] + pd.Timedelta(days=min(120, max((f.index[-1] - f.index[split]).days - 10, 0)))).normalize()
        wk_start += pd.Timedelta(days=(7 - wk_start.dayofweek) % 7)
        wm = (tt >= wk_start) & (tt < wk_start + pd.Timedelta(days=7)) & common
        week_data[tag] = (tt[wm], y[wm], {c: P[c].values[wm] for c in dict.fromkeys([P_NAIVE, best] + [m for m in models_here if m == "BU final"])}, wk_start)
        # weekly profile
        if tag == "60min_h1" or ("60min_h1" not in [f"{a}min_h{b}" for a, b in E.CONFIGS] and not prof_data.get("_wp")):
            wp = pd.Series(y[dv]).groupby(key_w[dv] // 60).mean()
            prof_data["_wp"] = (wp, tag)

    # ------------------------------------------------------------ summary
    R = pd.DataFrame(all_rows)
    head("SUMMARY: how much better than the strongest simple rule?")
    for tag in [f"{a}min_h{b}" for a, b in E.CONFIGS]:
        t = R[(R.config == tag) & (R.set == "test")]
        if t.empty:
            continue
        bl = t[t.type == "baseline"].sort_values("RMSE")
        out(f"{tag}: persistence RMSE {t[t.name == P_NAIVE].RMSE.iloc[0]:.4f} | best baseline: {bl.iloc[0]['name']} RMSE {bl.iloc[0].RMSE:.4f} "
            f"(skill vs persistence {bl.iloc[0]['skill vs persistence']:+.3f})")
        for _, r in t[t.type == "model"].sort_values("RMSE").iterrows():
            out(f"        {r['name']}: RMSE {r.RMSE:.4f} | skill vs persistence {r['skill vs persistence']:+.3f} | skill vs best baseline {r['skill vs best baseline']:+.3f}")
    out("\nHow to read: a skill vs best baseline of 0.10 means the model's RMSE is 10% lower than the strongest simple rule. Skill is comparable across horizons\n"
        "better than raw RMSE (the targets differ), but it still compares different targets, so use it to see the size of the gain, not to rank resolutions.")
    R.to_csv(os.path.join(REPORT_DIR, "baselines_results.csv"), index=False)
    with open(os.path.join(REPORT_DIR, "baselines_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES))

    # ------------------------------------------------------------ plots
    cfg_tags = [f"{a}min_h{b}" for a, b in E.CONFIGS]
    n = len(cfg_tags)
    nc = 2
    nr = (n + 1) // 2
    # 1 RMSE bars
    fig, axs = plt.subplots(nr, nc, figsize=(13, 3.6 * nr), squeeze=False)
    for ax, tag in zip(axs.ravel(), cfg_tags):
        hp, best, T, mh = prof_data[tag]
        s = T["RMSE"].sort_values(ascending=True)
        cols = ["#d97706" if k in mh else ("#1d4ed8" if k == best else "#9ca3af") for k in s.index]
        ax.barh(range(len(s)), s.values, color=cols)
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels(s.index, fontsize=8)
        ax.invert_yaxis()
        for i, v in enumerate(s.values):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)
        ax.set_title(f"{tag}  (final test)", fontsize=10)
        ax.set_xlabel("RMSE (kW)")
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("RMSE of simple baselines (grey), the best baseline (blue) and the models (orange)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "baselines_rmse.png"), dpi=150)
    plt.close(fig)
    # 2 skill vs best baseline
    sk = R[(R.set == "test") & (R.type == "model")]
    if not sk.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        mods = [m for m in MODELS if m in set(sk.name)]
        w = 0.8 / max(len(mods), 1)
        for i, m in enumerate(mods):
            vals = [sk[(sk.config == t) & (sk.name == m)]["skill vs best baseline"].mean() for t in cfg_tags]
            ax.bar(np.arange(len(cfg_tags)) + i * w, vals, width=w, label=m)
        ax.set_xticks(np.arange(len(cfg_tags)) + w * (len(mods) - 1) / 2)
        ax.set_xticklabels(cfg_tags)
        ax.set_ylabel("skill vs best baseline (1 - RMSE ratio)")
        ax.axhline(0, color="k", lw=0.6)
        ax.legend(fontsize=8)
        ax.set_title("How much lower is the model RMSE than the strongest simple rule")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, "baselines_skill.png"), dpi=150)
        plt.close(fig)
    # 3 hourly rmse
    fig, axs = plt.subplots(nr, nc, figsize=(13, 3.4 * nr), squeeze=False)
    for ax, tag in zip(axs.ravel(), cfg_tags):
        hp, best, T, mh = prof_data[tag]
        for c in hp.columns:
            ax.plot(hp.index, hp[c], label=c, lw=1.4)
        ax.set_title(tag, fontsize=10)
        ax.set_xlabel("hour of the target bin")
        ax.set_ylabel("RMSE (kW)")
        ax.legend(fontsize=7)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "baselines_hourly_rmse.png"), dpi=150)
    plt.close(fig)
    # 4 one test week
    fig, axs = plt.subplots(n, 1, figsize=(13, 2.9 * n), squeeze=False)
    for ax, tag in zip(axs.ravel(), cfg_tags):
        t_, y_, preds, ws = week_data[tag]
        if len(t_) == 0:
            ax.axis("off")
            continue
        ax.plot(t_, y_, color="k", lw=1.3, label="actual")
        for c, v in preds.items():
            ax.plot(t_, v, lw=1, label=c)
        ax.set_title(f"{tag}: one test week starting {ws.date()} (chosen by rule, not by result)", fontsize=9)
        ax.set_ylabel("kW")
        ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "baselines_example_week.png"), dpi=150)
    plt.close(fig)
    # 5 weekly profile
    if "_wp" in prof_data:
        wp, tg = prof_data["_wp"]
        fig, ax = plt.subplots(figsize=(11, 3.3))
        ax.plot(wp.index / 1.0, wp.values, color="#1d4ed8")
        for d in range(8):
            ax.axvline(d * 24 - 0.5 + 0.5, color="#d1d5db", lw=0.6)
        ax.set_xticks([d * 24 + 12 for d in range(7)])
        ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ax.set_ylabel("mean target (kW)")
        ax.set_title(f"Average load by hour of the week, development rows only ({tg}); the profile baselines are built from this")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, "baselines_weekly_profile.png"), dpi=150)
        plt.close(fig)
    out(f"\nSaved in {REPORT_DIR}: baselines_report.txt, baselines_results.csv\nSaved in {PLOT_DIR}: baselines_rmse.png, baselines_skill.png, "
        "baselines_hourly_rmse.png, baselines_example_week.png, baselines_weekly_profile.png")
    with open(os.path.join(REPORT_DIR, "baselines_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES))


if __name__ == "__main__":
    main()