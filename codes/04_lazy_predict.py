r"""
04_lazy_predict.py  -  quick screening of many regression models (Lazy Predict)   (2026-12-01)
===========================================================================================
Save as:  ELF_UCI_Household\codes\04_lazy_predict.py      Run: Spyder, F5.  Needs 01. About 10-30 min (most of it ensembles at 15 min).

QUESTION: which model families are worth tuning later? Each model is fitted ONCE with default settings on the 2D table
(feature set v1 of elf_common, no weather) and scored on the same rows. Nothing here is a final result.

SPLIT (inside the development set only; the final test is not touched):
    screen-train = first 80% of the development rows (at 15 min only the most recent TRAIN_MAX_ROWS of them, for speed)
    screen-valid = last 20% of the development rows      (horizon - 1 rows purged in between)
References on the same screen-valid rows: persistence and ols_blend (the best simple rule of 03, refitted on screen-train).

ENGINE: lazypredict.LazyRegressor (scaling + imputation inside). If lazypredict fails for any reason, the same screening
is done with an own loop over the scikit-learn regressors (+ XGBoost / LightGBM if installed) -> ENGINE in the outputs.

Outputs (results\04_lazy_predict\):
    lazy_<config>.csv       every model: RMSE, MAE, R2, CVRMSE, NRMSE, skill vs persistence / ols_blend, seconds
    lazy_top.json           the models that beat ols_blend, per config (candidates for 10-13)
    lazy_report.txt         the tables
    lazy_<config>.png       top models vs the two references
Rows also go to results\leaderboard.csv with split = 'dev_screen'.
"""
import io
import sys
import time
import warnings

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
CONFIGS = ["15x1", "60x1"]          # add "15x4" if wanted
TRAIN_MAX_ROWS = 30_000             # cap of screen-train rows (most recent ones); None = all  (60 min has ~21k anyway)
INCLUDE_SLOW = False                # True = also GradientBoostingRegressor, ARD, MLP, KNN ... (much slower)
FORCE_OWN_LOOP = False              # True = skip lazypredict and use the own loop
TOP_N_PLOT = 20
SHOW_PLOTS = True
DPI = 150
# models that take hours on ~100k x 259 or do not apply to this problem
EXCLUDE = {"SVR", "NuSVR", "KernelRidge", "GaussianProcessRegressor", "QuantileRegressor", "TheilSenRegressor",
           "RadiusNeighborsRegressor", "IsotonicRegression", "MultiOutputRegressor", "RegressorChain",
           "MultiTaskElasticNet", "MultiTaskElasticNetCV", "MultiTaskLasso", "MultiTaskLassoCV",
           "PLSCanonical", "CCA", "StackingRegressor", "VotingRegressor", "TransformedTargetRegressor"}
SLOW = {"GradientBoostingRegressor", "ARDRegression", "MLPRegressor", "KNeighborsRegressor", "LassoLarsCV",
        "LarsCV", "ElasticNetCV", "LassoCV", "OrthogonalMatchingPursuitCV", "RANSACRegressor", "AdaBoostRegressor",
        "BaggingRegressor"}
# -----------------------------------------------------------------------------------------------------------

OUT = C.out_dir(__file__)
log = io.StringIO()
warnings.filterwarnings("ignore")
SKIP = EXCLUDE | (set() if INCLUDE_SLOW else SLOW)


def say(*a):
    print(*a)
    print(*a, file=log)


def screen_split(name):
    d = C.make_dataset(name, verbose=False)
    X, y = d["X"], d["Y"]["active"]
    dev, _ = C.split_dev_final(X.index, name)
    Xd, yd, nd = X[dev], y[dev], d["naive"][dev]
    n = len(Xd)
    cut = int(n * 0.8)
    gap = d["cfg"]["gap"]
    tr = np.arange(0, cut - gap)
    if TRAIN_MAX_ROWS and len(tr) > TRAIN_MAX_ROWS:
        tr = tr[-TRAIN_MAX_ROWS:]
    va = np.arange(cut, n)
    return d, Xd, yd, nd, tr, va


def ols_blend_ref(d, Xd, yd, tr, va):
    """The best simple rule of 03 (persistence + profile_week + mean of 4 same weekdays), fitted on screen-train."""
    c = d["cfg"]
    b = C.load_table(C.P.PREPARED_DIR / f"bins_{c['res']}min")["Global_active_power_mean"]
    spd, H = c["spd"], c["horizon"]
    m4 = pd.concat([b.shift(k * 7 * spd - H) for k in (1, 2, 3, 4)], axis=1).mean(axis=1, skipna=False).reindex(Xd.index)
    tt = Xd.index + np.timedelta64(int(c["lead_min"]), "m")
    key = pd.Series(tt.dayofweek * 1440 + tt.hour * 60 + tt.minute, index=Xd.index)
    prof = yd.iloc[tr].groupby(key.iloc[tr]).mean()
    pw = key.map(prof).fillna(yd.iloc[tr].mean())
    pers = d["naive"]["naive_persistence"].reindex(Xd.index)
    A = np.column_stack([pers, pw, m4, np.ones(len(Xd))])
    ok = ~np.isnan(A[tr]).any(axis=1)
    coef, *_ = np.linalg.lstsq(A[tr][ok], yd.values[tr][ok], rcond=None)
    out = A[va] @ coef
    fallback = np.isnan(out)                      # rows without 4 weeks of history -> persistence
    out[fallback] = pers.values[va][fallback]
    return out


def wanted_names():
    import importlib
    names = [nm for names in OWN_MODELS.values() for nm in names]
    for nm, mod in (("XGBRegressor", "xgboost"), ("LGBMRegressor", "lightgbm"), ("CatBoostRegressor", "catboost")):
        try:
            importlib.import_module(mod); names.append(nm)
        except ImportError:
            pass
    return [n for n in names if n not in SKIP]


def run_lazy(Xtr, Xva, ytr, yva):
    """lazypredict with ONLY our list of models. The way to pass the list changed between versions (classes in 0.2.x,
    names in 0.4.x), so a 300-row trial checks which form this version obeys before the real run. If neither form
    gives exactly our list (e.g. it would silently run SVR / GaussianProcess for hours), we stop and use the own loop."""
    import lazypredict
    import lazypredict.Supervised as LS
    want = wanted_names()
    forms = [("names", want)]
    reg_tab = getattr(LS, "REGRESSORS", None)
    if isinstance(reg_tab, (list, tuple)) and reg_tab and isinstance(reg_tab[0], tuple):
        forms.append(("classes", [cls for nm, cls in reg_tab if nm in want]))
    ok_form = None
    for label, regs in forms:
        try:
            lz = LS.LazyRegressor(verbose=0, ignore_warnings=True, predictions=True, regressors=regs)
            m, _ = lz.fit(Xtr.iloc[-300:], Xva.iloc[:100], ytr.iloc[-300:], yva.iloc[:100])
            got = set(m.index)
            if got and got <= set(want):
                ok_form = (label, regs); break
            print(f"      trial with {label}: unexpected models {sorted(got - set(want))[:5]} -> not used")
        except Exception as e:
            print(f"      trial with {label}: {type(e).__name__}: {e}")
    if ok_form is None:
        raise RuntimeError("could not restrict lazypredict to our list of models")
    t0 = time.time()
    lz = LS.LazyRegressor(verbose=0, ignore_warnings=True, predictions=True, regressors=ok_form[1])
    models, preds = lz.fit(Xtr, Xva, ytr, yva)
    secs = models["Time Taken"].to_dict() if "Time Taken" in models.columns else {}
    say(f"   lazypredict {getattr(lazypredict, '__version__', '?')} (models passed as {ok_form[0]}): "
        f"{len(models)} models in {time.time() - t0:.0f} s")
    return {m: np.asarray(preds[m]) for m in preds.columns}, secs


# fixed list for the own loop (sklearn's all_estimators() imports every module in the sklearn folder, so a stray file
# saved there by mistake would be executed; a fixed list avoids that and keeps the screening reproducible)
OWN_MODELS = {
    "sklearn.linear_model": ["LinearRegression", "Ridge", "RidgeCV", "BayesianRidge", "Lasso", "LassoCV", "LassoLars",
                             "LassoLarsCV", "LassoLarsIC", "ElasticNet", "ElasticNetCV", "Lars", "LarsCV",
                             "OrthogonalMatchingPursuit", "OrthogonalMatchingPursuitCV", "HuberRegressor", "ARDRegression",
                             "RANSACRegressor", "SGDRegressor", "PassiveAggressiveRegressor", "PoissonRegressor",
                             "GammaRegressor", "TweedieRegressor"],
    "sklearn.ensemble": ["HistGradientBoostingRegressor", "RandomForestRegressor", "ExtraTreesRegressor",
                         "GradientBoostingRegressor", "AdaBoostRegressor", "BaggingRegressor"],
    "sklearn.tree": ["DecisionTreeRegressor", "ExtraTreeRegressor"],
    "sklearn.neighbors": ["KNeighborsRegressor"],
    "sklearn.svm": ["LinearSVR"],
    "sklearn.cross_decomposition": ["PLSRegression"],
    "sklearn.neural_network": ["MLPRegressor"],
    "sklearn.dummy": ["DummyRegressor"],
}


def run_own(Xtr, Xva, ytr, yva):
    import importlib
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cands = []
    for mod, names in OWN_MODELS.items():
        m = importlib.import_module(mod)
        cands += [(nm, getattr(m, nm)) for nm in names if nm not in SKIP and hasattr(m, nm)]
    for nm, mod, attr, kw in (("XGBRegressor", "xgboost", "XGBRegressor", {"n_jobs": -1}),
                              ("LGBMRegressor", "lightgbm", "LGBMRegressor", {"verbose": -1}),
                              ("CatBoostRegressor", "catboost", "CatBoostRegressor", {"verbose": 0})):
        try:
            cls = getattr(importlib.import_module(mod), attr)
            cands.append((nm, (lambda cls=cls, kw=kw: cls(random_state=C.RANDOM_STATE, **kw))))
        except ImportError:
            pass
    preds, secs = {}, {}
    for nm, cls in cands:
        t0 = time.time()
        try:
            est = cls()
            if "random_state" in est.get_params():
                est.set_params(random_state=C.RANDOM_STATE)
            if "n_jobs" in est.get_params():
                est.set_params(n_jobs=-1)
            pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
            pipe.fit(Xtr, ytr)
            preds[nm] = pipe.predict(Xva)
            secs[nm] = time.time() - t0
            print(f"      {nm:35s} {secs[nm]:7.1f} s")
        except Exception as e:                     # some estimators need special inputs: just skip them
            print(f"      {nm:35s} skipped ({type(e).__name__})")
    return preds, secs


C.banner(f"04_lazy_predict  |  configs {CONFIGS}  |  train cap {TRAIN_MAX_ROWS}  |  slow models {'IN' if INCLUDE_SLOW else 'OUT'}")
top = {}
for name in CONFIGS:
    d, Xd, yd, nd, tr, va = screen_split(name)
    Xtr, Xva, ytr, yva = Xd.iloc[tr], Xd.iloc[va], yd.iloc[tr], yd.iloc[va]
    say(f"\n[{name}] screen-train {len(tr):,} rows ({Xtr.index.min():%Y-%m-%d} .. {Xtr.index.max():%Y-%m-%d}) | "
        f"screen-valid {len(va):,} rows ({Xva.index.min():%Y-%m-%d} .. {Xva.index.max():%Y-%m-%d}) | features {Xd.shape[1]}")
    engine = "own loop"
    if not FORCE_OWN_LOOP:
        try:
            preds, secs = run_lazy(Xtr, Xva, ytr, yva)
            engine = "lazypredict"
        except Exception as e:
            say(f"   lazypredict did not run ({type(e).__name__}: {e}) -> own loop over scikit-learn regressors")
    if engine == "own loop":
        preds, secs = run_own(Xtr, Xva, ytr, yva)

    ref = {"REF persistence": nd["naive_persistence"].iloc[va].values, "REF ols_blend": ols_blend_ref(d, Xd, yd, tr, va)}
    rows = []
    for nm, p in {**ref, **preds}.items():
        p = np.asarray(p, float)
        if not np.isfinite(p).all():
            continue
        m = C.metrics(yva, p)
        rows.append({"model": nm, **m, "seconds": round(secs.get(nm, 0.0), 1)})
        if not nm.startswith("REF"):
            C.log_result(__file__, name, nm, "dev_screen", yva, p, notes=f"default params, {engine}, train {len(tr)} rows")
    T = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    rp = T.set_index("model").loc["REF persistence", "RMSE"]
    rb = T.set_index("model").loc["REF ols_blend", "RMSE"]
    T["skill_vs_persistence"] = 1 - T["RMSE"] / rp
    T["skill_vs_ols_blend"] = 1 - T["RMSE"] / rb
    T["diverged"] = T["RMSE"] > 3 * rp                 # unscaled defaults that blow up (e.g. SGD, Lars): kept in the CSV only
    T.insert(0, "engine", engine)
    T.to_csv(OUT / f"lazy_{name}.csv", index=False)
    ok = T[~T["diverged"]]
    beat = ok[(ok["skill_vs_ols_blend"] > 0) & ~ok["model"].str.startswith("REF")]["model"].tolist()
    top[name] = beat
    with pd.option_context("display.float_format", "{:.4f}".format):
        say(ok[["model", "RMSE", "MAE", "R2", "CVRMSE_pct", "skill_vs_persistence", "skill_vs_ols_blend", "seconds"]]
            .head(40).to_string(index=False))
    if T["diverged"].any():
        say(f"   diverged with default settings (left out): {T.loc[T['diverged'], 'model'].tolist()}")
    say(f"   models better than ols_blend: {len(beat)} of {len(T) - 2}  -> {beat[:10]}")

    P = ok[~ok["model"].str.startswith("REF")].head(TOP_N_PLOT).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(P) + 1.5))
    ax.barh(P["model"], P["RMSE"], color="#2a78d6")
    ax.axvline(rp, color="#e34948", ls="--", label=f"persistence {rp:.3f}")
    ax.axvline(rb, color="#eb6834", ls="-.", label=f"ols_blend {rb:.3f}")
    lo = min(P["RMSE"].min(), rb) * 0.95
    ax.set_xlim(lo, max(rp, P["RMSE"].max()) * 1.02)
    ax.set_xlabel("RMSE on screen-valid (kW)"); ax.set_title(f"{name}: default models ({engine})"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / f"lazy_{name}.png", dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)

C.save_json(top, OUT / "lazy_top.json")
(OUT / "lazy_report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}: lazy_<config>.csv/.png, lazy_top.json, lazy_report.txt  |  leaderboard rows: split = dev_screen")
