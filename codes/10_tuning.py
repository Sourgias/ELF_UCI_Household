r"""
10_tuning.py  -  hyperparameter tuning of the 2D models (Optuna), without touching the final test   (2026-12-03)
===============================================================================================================
Save as:  ELF_UCI_Household\codes\10_tuning.py      Run: Spyder, F5.  Needs 01 (elf_common >= 1.2), optuna.
Time: about TIMEOUT_MIN per model x config at most (default 10 min) + the evaluation. Can be stopped and re-run:
the Optuna studies are stored in results\10_tuning\optuna.db and CONTINUE where they stopped.

CANDIDATES (from the screening of 04): LightGBM, CatBoost, XGBoost (the backbone of the old pipeline), ExtraTrees.
Feature set v1, no weather (decision of 06).

HOW (no peeking at the final test):
  1. preflight : one tiny fit per model (2,000 rows) -> a library / version problem shows up in seconds, that model is skipped
  2. tuning    : Optuna (TPE) minimises the mean RMSE of the LAST TUNE_FOLDS forward folds of the development set.
                 Boosting models use early stopping on the validation fold -> the number of trees is found, not guessed
                 (final number of trees = mean best iteration x TREES_SCALE, because the final fit has more data).
  3. evaluate  : best settings -> elf_common.run_protocol (4 folds dev_oof + final fit on all dev, test once).
                 NOTE: dev_oof overlaps the data used for tuning, so it is a bit optimistic; the final test is clean.
  4. compare   : with the untuned LightGBM of 05 on the final test (day-block bootstrap), plus the plain average of the
                 tuned models (an ensemble that needs no fitting).

Outputs (results\10_tuning\): best_params.json (all models x configs), trials_<model>_<config>.csv, scores.csv,
  predictions_<config>_<split>.csv, report.txt, 01_final_rmse.png, 02_tuning_history.png  (+ leaderboard rows)
"""
import io
import json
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
CONFIGS = ["15x1", "60x1", "15x4"]
MODELS = ["lgbm", "catboost", "xgb", "extratrees"]
N_TRIALS = 60                # max Optuna trials per model x config (per run; a re-run adds trials to the same study)
TIMEOUT_MIN = 10             # max tuning minutes per model x config (per run)
TUNE_FOLDS = 2               # last k of the 4 forward folds of the development set are used for tuning
MAX_TREES = 4000             # upper bound for boosting; early stopping decides
EARLY_STOP = 100
TREES_SCALE = 1.10
ET_TRAIN_CAP = 40_000        # ExtraTrees is slow: tuning fits use at most the most recent N rows (evaluation uses all)
ET_TREES = 300
SKIP_TUNING_IF_DONE = False  # True = do not add trials, only evaluate the best settings already stored
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.2", "elf_common.py v1.2 or newer is needed"
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)
OUT = C.out_dir(__file__)
DB = f"sqlite:///{(OUT / 'optuna.db').as_posix()}"
BEST_FILE = OUT / "best_params.json"
log = io.StringIO()


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


# ------------------------------------------------------------------------------------------------ models
def space(model, trial):
    """Search space per model (fixed knobs are added in fit_model)."""
    if model == "lgbm":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True)}
    if model == "xgb":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 100, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True)}
    if model == "catboost":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "depth": trial.suggest_int("depth", 4, 10),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
                "random_strength": trial.suggest_float("random_strength", 1e-3, 5, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0)}
    if model == "extratrees":
        return {"max_features": trial.suggest_float("max_features", 0.1, 1.0),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
                "max_depth": trial.suggest_categorical("max_depth", [12, 18, 25, 40, 0])}   # 0 = no limit
    raise ValueError(model)


def fit_model(model, p, Xa, ya, Xv=None, yv=None, n_trees=None):
    """Fit one model. With (Xv, yv) and no n_trees: early stopping -> returns (model, best_iteration).
    With n_trees: fixed number of trees (final / evaluation fits) -> returns (model, n_trees)."""
    rs = C.RANDOM_STATE
    es = Xv is not None and n_trees is None
    if model == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(**p, n_estimators=n_trees or MAX_TREES, subsample_freq=1, random_state=rs, n_jobs=-1, verbose=-1)
        if es:
            m.fit(Xa, ya, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            return m, int(m.best_iteration_ or MAX_TREES)
        return m.fit(Xa, ya), n_trees
    if model == "xgb":
        import xgboost as xgb
        kw = dict(p, n_estimators=n_trees or MAX_TREES, tree_method="hist", random_state=rs, n_jobs=-1)
        if es:
            m = xgb.XGBRegressor(**kw, early_stopping_rounds=EARLY_STOP, eval_metric="rmse")
            m.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
            return m, int(m.best_iteration) + 1
        return xgb.XGBRegressor(**kw).fit(Xa, ya), n_trees
    if model == "catboost":
        from catboost import CatBoostRegressor
        kw = dict(p, iterations=n_trees or MAX_TREES, loss_function="RMSE", random_seed=rs, verbose=0, thread_count=-1)
        if es:
            m = CatBoostRegressor(**kw, od_type="Iter", od_wait=EARLY_STOP)
            m.fit(Xa, ya, eval_set=(Xv, yv), use_best_model=True)
            return m, int(m.get_best_iteration()) + 1
        return CatBoostRegressor(**kw).fit(Xa, ya), n_trees
    if model == "extratrees":
        from sklearn.ensemble import ExtraTreesRegressor
        q = dict(p)
        q["max_depth"] = q.get("max_depth") or None
        m = ExtraTreesRegressor(n_estimators=ET_TREES, n_jobs=-1, random_state=rs, **q)
        return m.fit(Xa, ya), ET_TREES
    raise ValueError(model)


def available(model):
    mod = {"lgbm": "lightgbm", "xgb": "xgboost", "catboost": "catboost", "extratrees": "sklearn"}[model]
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


def preflight(model, X, y):
    """Tiny fit with early stopping and a tiny fixed fit: catches API / version problems in seconds."""
    p = space(model, optuna.trial.FixedTrial(DEFAULTS[model]))
    Xa, ya, Xv, yv = X.iloc[:1500], y.iloc[:1500], X.iloc[1500:2000], y.iloc[1500:2000]
    m, it = fit_model(model, p, Xa, ya, Xv, yv)
    fit_model(model, p, Xa, ya, n_trees=min(it, 50))[0].predict(Xv)


DEFAULTS = {"lgbm": {"learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8,
                     "reg_lambda": 1.0, "reg_alpha": 0.01},
            "xgb": {"learning_rate": 0.03, "max_depth": 7, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8,
                    "reg_lambda": 1.0, "reg_alpha": 0.01, "gamma": 0.001},
            "catboost": {"learning_rate": 0.08, "depth": 8, "l2_leaf_reg": 3, "random_strength": 1, "subsample": 0.8},
            "extratrees": {"max_features": 0.5, "min_samples_leaf": 5, "max_depth": 0}}


# ------------------------------------------------------------------------------------------------ main
best_all = json.loads(BEST_FILE.read_text()) if BEST_FILE.exists() else {}
models = [m for m in MODELS if available(m)]
missing = [m for m in MODELS if m not in models]
C.banner(f"10_tuning  |  configs {CONFIGS}  |  models {models}" + (f"  (not installed: {missing})" if missing else "")
         + f"  |  {N_TRIALS} trials / {TIMEOUT_MIN} min max per model x config")

rows, store, hist = [], {}, {}
for name in CONFIGS:
    d = C.make_dataset(name)
    X, y = d["X"], d["Y"]["active"]
    dev, fin = C.split_dev_final(X.index, name)
    Xd, yd = X[dev], y[dev]
    folds = C.time_folds(len(Xd), name, 4)[-TUNE_FOLDS:]
    preds = {"oof": {}, "final": {}}
    for model in models:
        key = f"{model}_{name}"
        try:
            preflight(model, Xd, yd)
        except Exception as e:
            say(f"   [{name}] {model}: preflight FAILED ({type(e).__name__}: {e}) -> skipped")
            continue
        # ---------------- tuning
        study = optuna.create_study(study_name=key, storage=DB, load_if_exists=True, direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=C.RANDOM_STATE))
        if len(study.trials) == 0:
            study.enqueue_trial(DEFAULTS[model])            # trial 0 = the settings of 05, as a reference point

        def objective(trial, model=model):
            p = space(model, trial)
            rmses, iters = [], []
            for tr, te in folds:
                tr_ = tr[-ET_TRAIN_CAP:] if model == "extratrees" else tr
                m, it = fit_model(model, p, Xd.iloc[tr_], yd.iloc[tr_], Xd.iloc[te], yd.iloc[te])
                rmses.append(C.metrics(yd.iloc[te], m.predict(Xd.iloc[te]))["RMSE"])
                iters.append(it)
                trial.report(float(np.mean(rmses)), len(rmses))
            trial.set_user_attr("n_trees", int(np.mean(iters)))
            return float(np.mean(rmses))

        n_before = len([t for t in study.trials if t.state.name == "COMPLETE"])
        if not (SKIP_TUNING_IF_DONE and n_before > 0):
            t0 = time.time()
            study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT_MIN * 60, catch=(Exception,))
            print(f"   [{name}] {model}: tuning {time.time() - t0:.0f} s")
        done = [t for t in study.trials if t.state.name == "COMPLETE"]
        if not done:
            say(f"   [{name}] {model}: no completed trial -> skipped"); continue
        bt = study.best_trial
        n_trees = max(int(bt.user_attrs.get("n_trees", ET_TREES) * (TREES_SCALE if model != "extratrees" else 1)), 50)
        default_rmse = next((t.value for t in done if t.number == 0), np.nan)
        best_all[key] = {"params": bt.params, "n_trees": n_trees, "tune_rmse": bt.value, "default_rmse": default_rmse,
                         "trials": len(done), "best_trial": bt.number}
        say(f"   [{name}] {model}: {len(done)} trials (+{len(done) - n_before} now) | tuning RMSE default {default_rmse:.4f} -> "
            f"best {bt.value:.4f} (trial {bt.number}) | trees {n_trees} | {bt.params}")
        study.trials_dataframe().to_csv(OUT / f"trials_{key}.csv", index=False)
        hist[(name, model)] = [t.value for t in done]
        BEST_FILE.write_text(json.dumps(best_all, indent=1), encoding="utf-8")

        # ---------------- evaluation with the full protocol
        p_best = space(model, optuna.trial.FixedTrial(bt.params))

        def fp(Xa, ya, Xb, model=model, p_best=p_best, n_trees=n_trees):
            return fit_model(model, p_best, Xa, ya, n_trees=n_trees)[0].predict(Xb)

        r = C.run_protocol(fp, X, y, name, 4, label=f"[{name}] {model}", verbose=False)
        preds["oof"][f"{model}_tuned"], preds["final"][f"{model}_tuned"] = r["oof"], r["final"]
        print(f"   [{name}] {model}: evaluation {r['seconds']:.0f} s")

    tuned = list(preds["final"])
    if not tuned:
        continue
    # references: untuned LightGBM of 05 (if 05 was run) + the plain average of the tuned models
    for split, k in (("dev_oof", "oof"), ("final", "final")):
        D = pd.DataFrame(preds[k]).dropna()
        if len(tuned) > 1:
            D["mean_of_tuned"] = D[tuned].mean(axis=1)
        f05 = C.P.RESULTS_DIR / "05_baseline_models" / f"predictions_{name}_{split}.csv"
        if f05.exists():
            b05 = pd.read_csv(f05, index_col=0, parse_dates=True)
            col = C.gbm_name()
            if col in b05.columns:
                D = D.join(b05[[col, "ols_blend"]].rename(columns={col: f"{col}_05_untuned"}), how="inner")
        yy = y.loc[D.index]
        D.assign(actual=yy).to_csv(OUT / f"predictions_{name}_{split}.csv")
        store[(name, split)] = (D, yy)
        for col in D.columns:
            m = C.metrics(yy, D[col])
            rows.append({"config": name, "split": split, "model": col, "rows": len(D), **m})
            if col in tuned or col == "mean_of_tuned":
                C.log_result(__file__, name, col, split, yy, D[col], notes="Optuna on last dev folds, no weather")
    S = pd.DataFrame([r for r in rows if r["config"] == name])
    say(f"\n[{name}] RMSE (kW)")
    say(S.pivot(index="model", columns="split", values="RMSE")[["dev_oof", "final"]].sort_values("final").round(4).to_string())
    D, yy = store[(name, "final")]
    ref = f"{C.gbm_name()}_05_untuned"
    if ref in D.columns:
        for col in tuned + (["mean_of_tuned"] if "mean_of_tuned" in D.columns else []):
            b = C.block_bootstrap(yy, D[col], D[ref], block=d["cfg"]["spd"], n_boot=N_BOOT)
            say(f"   {col:18s} vs {ref} (final): {b['change_pct']:+.2f}%  95% CI {b['ci_low']:+.2f} .. {b['ci_high']:+.2f}")

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)

# ---------------------------------------------------------------- plots
if len(scores):
    F = scores[scores.split == "final"]
    order = [m for m in ["ols_blend", f"{C.gbm_name()}_05_untuned"] + [f"{m}_tuned" for m in MODELS] + ["mean_of_tuned"] if m in set(F.model)]
    cfgs = [c for c in CONFIGS if c in set(F.config)]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.8 / len(order)
    for i, mname in enumerate(order):
        v = [F[(F.config == c) & (F.model == mname)]["RMSE"].min() for c in cfgs]
        ax.bar(np.arange(len(cfgs)) + i * w, v, width=w, label=mname)
    ax.set_xticks(np.arange(len(cfgs)) + w * (len(order) - 1) / 2); ax.set_xticklabels(cfgs)
    ax.set_ylabel("RMSE on the final test (kW)"); ax.set_title("Tuned models vs untuned (05) and the best simple rule")
    lo = F[F.model.isin(order)]["RMSE"].min() * 0.9
    ax.set_ylim(lo, None); ax.legend(fontsize=8, ncol=2)
    finish(fig, "01_final_rmse.png")
if hist:
    fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5 * len(CONFIGS), 4))
    for a, name in zip(np.atleast_1d(ax), CONFIGS):
        for (cfg_, model), vals in hist.items():
            if cfg_ == name:
                a.plot(np.minimum.accumulate(vals), label=model)
        a.set_title(name); a.set_xlabel("trial"); a.set_ylabel("best tuning RMSE so far")
    np.atleast_1d(ax)[-1].legend(fontsize=8)
    finish(fig, "02_tuning_history.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}: best_params.json, trials_*.csv, scores.csv, predictions_*.csv, report.txt, plots  |  leaderboard updated")
