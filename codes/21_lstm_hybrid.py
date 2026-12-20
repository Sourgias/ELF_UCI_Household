r"""
21_lstm_hybrid.py  -  smarter data setups for the LSTM: + 2D context features, and the CHANGE as target   (2026-12-08)
=====================================================================================================================
Save as:  ELF_UCI_Household\codes\21_lstm_hybrid.py      Run: Spyder, F5.  Needs 01, 05, 10, 20 (elf_common >= 1.3), TensorFlow.
Time on CPU: about 40-60 min for the 3 configs with 2 seeds (60x1 alone: a few minutes).

WHY: in 20 the LSTM on raw windows learned real patterns (about Ridge level, far above the simple rules) but stayed
5-17% behind LightGBM. Two things a short window cannot easily give it:
  (1) CONTEXT outside the window: what happened at the same time yesterday / last week, and WHEN the target bin is
      (time of day, day of week, holiday)  -> a few 2D "static" features next to the window
  (2) an EASIER target: instead of the level of the next bin, the CHANGE from the last known bin (y - persistence);
      the network only has to learn how much it will go up or down

VARIANTS (identical samples, same lookback, same seeds):
    seq               window only, target = level                (= the setup of 20)
    seq_delta         window only, target = change
    seq_static        window + static features, target = level
    seq_static_delta  window + static features, target = change
Model: window -> LSTM(UNITS) ; [static -> concatenated] -> Dense(32, relu) -> Dense(1).
Each variant is trained with every seed in SEEDS; the reported forecast is the mean over the seeds.

STATIC FEATURES (all known at prediction time):
    total load in the target slot 1, 2, 7 days earlier; water heater (sub3) and unmetered in the target slot 1 day earlier;
    time of day and day of week of the TARGET bin (sin/cos); holiday and weekend flags of the target day.

PROTOCOL as in 20: dev_holdout (last fold of the development set) to compare the variants, then final (train on all dev,
test once). Compared on the same rows with: LSTM of 20, LightGBM of 05, mean of the tuned 2D models of 10, ols_blend.

Outputs (results\21_lstm_hybrid\): scores.csv, predictions_<config>_<split>.csv, report.txt,
    01_variants.png, 02_vs_2d.png  (+ leaderboard rows)
"""
import io
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
sys.path.insert(0, _HERE)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import elf_common as C

# ------------------------------------------------------------------------------------------------ SETTINGS
CONFIGS = ["60x1", "15x1", "15x4"]
LOOKBACK = {"15x1": 16, "60x1": 24, "15x4": 96}     # from 20: longer windows did not help (15x4: 1 day was a bit better)
VARIANTS = ["seq", "seq_delta", "seq_static", "seq_static_delta"]
SEEDS = [42, 7]
UNITS = 64
BATCH = 256
MAX_EPOCHS = 40
PATIENCE = 5
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.10
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.3", "elf_common.py v1.3 or newer is needed (make_sequences)"
import tensorflow as tf
import keras

OUT = C.out_dir(__file__)
log = io.StringIO()


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


# ------------------------------------------------------------------------------------------------ data
def static_features(name, index):
    """Context features for the samples `index` (all known at the row stamp t)."""
    d = C.make_dataset(name, extras=True, verbose=False)
    X = d["X"]
    c = d["cfg"]
    S = X.loc[index, ["ex_ga_lag_1d", "ex_ga_lag_2d", "ex_ga_lag_7d", "ex_s3_lag_1d", "ex_um_lag_1d", "Is_Holiday", "Is_Weekend"]].copy()
    tt = index + np.timedelta64(int(c["lead_min"]), "m")                 # time of the TARGET bin
    mod = tt.hour * 60 + tt.minute
    S["target_tod_sin"], S["target_tod_cos"] = np.sin(2 * np.pi * mod / 1440.0), np.cos(2 * np.pi * mod / 1440.0)
    S["target_dow_sin"], S["target_dow_cos"] = np.sin(2 * np.pi * tt.dayofweek / 7.0), np.cos(2 * np.pi * tt.dayofweek / 7.0)
    return S


def scaled_grid(A, pos_train, lookback):
    last, first = int(np.max(pos_train)), max(int(np.min(pos_train)) - lookback + 1, 0)
    seen = A[first:last + 1]
    mu, sd = np.nanmean(seen, axis=0), np.nanstd(seen, axis=0)
    sd[sd < 1e-6] = 1.0
    return np.nan_to_num((A - mu) / sd, nan=0.0).astype(np.float32)


def dataset(Z_tf, pos, st, y, lookback, shuffle, seed):
    offs = tf.range(-lookback + 1, 1, dtype=tf.int64)
    if st is None:
        ds = tf.data.Dataset.from_tensor_slices((pos.astype(np.int64), y.astype(np.float32)))
        fn = lambda p, t: (tf.gather(Z_tf, p[:, None] + offs[None, :]), t)
    else:
        ds = tf.data.Dataset.from_tensor_slices((pos.astype(np.int64), st.astype(np.float32), y.astype(np.float32)))
        fn = lambda p, s, t: ((tf.gather(Z_tf, p[:, None] + offs[None, :]), s), t)
    if shuffle:
        ds = ds.shuffle(min(len(pos), 50_000), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(BATCH).map(fn, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def build_model(lookback, n_ch, n_static):
    win = keras.Input(shape=(lookback, n_ch), name="window")
    h = keras.layers.LSTM(UNITS)(win)
    inputs = [win]
    if n_static:
        st = keras.Input(shape=(n_static,), name="static")
        h = keras.layers.Concatenate()([h, st])
        inputs.append(st)
    h = keras.layers.Dense(32, activation="relu")(h)
    out = keras.layers.Dense(1)(h)
    m = keras.Model(inputs if len(inputs) > 1 else inputs[0], out)
    m.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss="mse")
    return m


def fit_predict(S, ST, variant, tr, pr, seed, label, max_epochs=MAX_EPOCHS):
    """S = make_sequences output, ST = static array aligned with S (or None), tr/pr = boolean masks over the samples."""
    L = S["lookback"]
    use_static = "static" in variant
    delta = "delta" in variant
    pos = S["pos"]
    pers = S["A"][pos, 0].astype(np.float64)                  # channel 0 = active_mean of bin t = persistence (unscaled)
    target = S["y"] - pers if delta else S["y"].astype(np.float64)
    Z_tf = tf.constant(scaled_grid(S["A"], pos[tr], L))
    st = None
    if use_static:
        mu, sd = ST[tr].mean(axis=0), ST[tr].std(axis=0)
        sd[sd < 1e-6] = 1.0
        st = ((ST - mu) / sd).astype(np.float32)
    ym, ys = float(target[tr].mean()), float(target[tr].std())
    idx_tr = np.where(tr)[0]
    n_val = max(int(len(idx_tr) * VAL_FRACTION), 1)
    fit_i, val_i = idx_tr[:-n_val], idx_tr[-n_val:]
    sub = (lambda i: None) if st is None else (lambda i: st[i])
    keras.utils.set_random_seed(seed)
    model = build_model(L, S["A"].shape[1], 0 if st is None else st.shape[1])
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)]
    t0 = time.time()
    h = model.fit(dataset(Z_tf, pos[fit_i], sub(fit_i), (target[fit_i] - ym) / ys, L, True, seed),
                  validation_data=dataset(Z_tf, pos[val_i], sub(val_i), (target[val_i] - ym) / ys, L, False, seed),
                  epochs=max_epochs, callbacks=cb, verbose=0)
    pr_i = np.where(pr)[0]
    out = model.predict(dataset(Z_tf, pos[pr_i], sub(pr_i), np.zeros(len(pr_i)), L, False, seed), verbose=0).ravel() * ys + ym
    if delta:
        out = out + pers[pr_i]
    hist = pd.DataFrame(h.history)
    print(f"      {label}: {len(hist)} epochs (best {int(hist['val_loss'].idxmin()) + 1}), {time.time() - t0:.0f} s")
    return out


def reference_preds(name, split, index):
    ref = pd.DataFrame(index=index)
    s = "dev_oof" if split == "dev_holdout" else "final"
    for f, cols in ((C.P.RESULTS_DIR / "05_baseline_models" / f"predictions_{name}_{s}.csv", {"ols_blend": "ols_blend", C.gbm_name(): f"{C.gbm_name()}_05"}),
                    (C.P.RESULTS_DIR / "10_tuning" / f"predictions_{name}_{s}.csv", {"mean_of_tuned": "best_2D_mean_of_tuned_10"}),
                    (C.P.RESULTS_DIR / "20_lstm_sequence" / f"predictions_{name}_{split}.csv", {f"lstm_L{LOOKBACK[name]}": "lstm_20"})):
        if f.exists():
            b = pd.read_csv(f, index_col=0, parse_dates=True)
            have = {k: v for k, v in cols.items() if k in b.columns}
            ref = ref.join(b[list(have)].rename(columns=have))
    return ref


def preflight():
    S = C.make_sequences("60x1", 24, verbose=False)
    ST = static_features("60x1", S["index"]).to_numpy(np.float64)
    ok = ~np.isnan(ST).any(axis=1)
    idx = np.where(ok)[0]
    tr = np.zeros(len(ok), bool); tr[idx[:600]] = True
    pr = np.zeros(len(ok), bool); pr[idx[600:700]] = True
    for v in ("seq", "seq_static_delta"):
        p = fit_predict(S, np.nan_to_num(ST), v, tr, pr, 42, f"preflight {v}", max_epochs=1)
        assert np.isfinite(p).all() and len(p) == 100


# ------------------------------------------------------------------------------------------------ main
C.banner(f"21_lstm_hybrid  |  configs {CONFIGS}  |  lookback {LOOKBACK}  |  variants {VARIANTS}  |  seeds {SEEDS}  |  "
         f"TensorFlow {tf.__version__}, Keras {keras.__version__}")
preflight()
print("   preflight OK")

rows, store = [], {}
for name in CONFIGS:
    c = C.cfg(name)
    S = C.make_sequences(name, LOOKBACK[name])
    STdf = static_features(name, S["index"])
    ok = ~STdf.isna().any(axis=1).values                    # the first week has no 7-day lag -> dropped for ALL variants
    keep_idx = S["index"][ok]
    ST = STdf.to_numpy(np.float64)
    dev, fin = C.split_dev_final(keep_idx, name)
    tr_i, ho_i = C.time_folds(int(dev.sum()), name, 4)[-1]
    dev_idx = keep_idx[dev]
    tr_index, ho_index, fin_index = dev_idx[tr_i], dev_idx[ho_i], keep_idx[fin]
    sidx = pd.Index(S["index"])
    say(f"\n[{name}] lookback {LOOKBACK[name]} | samples {len(keep_idx):,} | dev-train {len(tr_index):,} -> dev-holdout "
        f"{len(ho_index):,} | final {len(fin_index):,} | static features {list(STdf.columns)}")
    P = {"dev_holdout": pd.DataFrame(index=ho_index), "final": pd.DataFrame(index=fin_index)}
    for split, trn, prd in (("dev_holdout", tr_index, ho_index), ("final", dev_idx, fin_index)):
        trm, prm = sidx.isin(trn), sidx.isin(prd)
        for v in VARIANTS:
            preds = [fit_predict(S, ST, v, trm, prm, sd, f"[{name}] {v} {split} seed {sd}") for sd in SEEDS]
            P[split][f"lstm_{v}"] = pd.Series(np.mean(preds, axis=0), index=sidx[prm])
    y = pd.Series(S["y"], index=sidx)
    for split in ("dev_holdout", "final"):
        D = P[split].join(reference_preds(name, split, P[split].index)).dropna(axis=1, how="all").dropna()
        yy = y.loc[D.index]
        D.assign(actual=yy).to_csv(OUT / f"predictions_{name}_{split}.csv")
        store[(name, split)] = (D, yy)
        for col in D.columns:
            m = C.metrics(yy, D[col])
            rows.append({"config": name, "split": split, "model": col, "rows": len(D), **m})
            if col.startswith("lstm_seq"):
                C.log_result(__file__, name, col, split, yy, D[col], notes=f"LSTM 1x{UNITS}, lookback {LOOKBACK[name]}, mean of {len(SEEDS)} seeds")
    T = pd.DataFrame([r for r in rows if r["config"] == name])
    say(T.pivot(index="model", columns="split", values="RMSE")[["dev_holdout", "final"]].sort_values("dev_holdout").round(4).to_string())
    best = T[(T.split == "dev_holdout") & T.model.str.startswith("lstm_seq")].sort_values("RMSE")["model"].iloc[0]
    D, yy = store[(name, "final")]
    say(f"   best variant on dev_holdout: {best}")
    for ref in [x for x in ("lstm_seq", "best_2D_mean_of_tuned_10", f"{C.gbm_name()}_05") if x in D.columns and x != best]:
        bt = C.block_bootstrap(yy, D[best], D[ref], block=c["spd"], n_boot=N_BOOT)
        say(f"   {best} vs {ref} (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)

# ---------------------------------------------------------------- plots
cfgs = [c for c in CONFIGS if (c, "final") in store]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
for a, split in zip(ax, ("dev_holdout", "final")):
    w = 0.8 / len(VARIANTS)
    for i, v in enumerate(VARIANTS):
        base = [scores[(scores.config == c) & (scores.split == split) & (scores.model == "lstm_seq")]["RMSE"].iloc[0] for c in cfgs]
        val = [scores[(scores.config == c) & (scores.split == split) & (scores.model == f"lstm_{v}")]["RMSE"].iloc[0] for c in cfgs]
        a.bar(np.arange(len(cfgs)) + i * w, 100 * (np.array(val) / np.array(base) - 1), width=w, label=v)
    a.axhline(0, color="#999", lw=0.8)
    a.set_xticks(np.arange(len(cfgs)) + w * (len(VARIANTS) - 1) / 2); a.set_xticklabels(cfgs)
    a.set_title(split); a.set_ylabel("RMSE change vs 'seq' (%)")
ax[1].legend(fontsize=8)
fig.suptitle("What each change to the data setup does to the LSTM (negative = better)")
finish(fig, "01_variants.png")

fig, ax = plt.subplots(1, len(cfgs), figsize=(5.5 * len(cfgs), 4.2))
for a, name in zip(np.atleast_1d(ax), cfgs):
    s = scores[(scores.config == name) & (scores.split == "final")].sort_values("RMSE", ascending=False)
    a.barh(s.model, s.RMSE, color=["#2a78d6" if m.startswith("lstm") else "#9a9a9a" for m in s.model])
    a.set_xlim(s.RMSE.min() * 0.9, s.RMSE.max() * 1.02); a.set_title(f"{name} - final test"); a.set_xlabel("RMSE (kW)")
fig.suptitle("LSTM variants (blue) vs 2D models and rules (grey)")
finish(fig, "02_vs_2d.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
