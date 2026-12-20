r"""
20_lstm_sequence.py  -  can an LSTM do better when it gets REAL sequences (3D) instead of the 2D table?   (2026-12-08)
=================================================================================================================
Save as:  ELF_UCI_Household\codes\20_lstm_sequence.py      Run: Spyder, F5.  Needs 01 (elf_common >= 1.3), 05, 10, TensorFlow.
Time on CPU: roughly 5-15 min per config x lookback (60x1 is the fastest -> start with CONFIGS = ["60x1"] for a first look).

WHY: in the old pipeline the LSTM got the same 2D table as XGBoost (lags, rolling means). The past was already squeezed
into columns, so the sequence carried nothing new (that is why 1 timestep worked as well as 16). Here the LSTM gets the
RAW recent history instead: for the row stamped t, the last L bins x 13 channels (elf_common.SEQ_CHANNELS: active mean /
last / max, reactive, voltage, sub1-3, unmetered, time of day, day of week). No lags, no rolling features.

SETUP (data setup = the professor's point):
    input   (samples, L, 13)   L = LOOKBACKS[config] (e.g. 1 day and 1 week of bins)
    model   LSTM(UNITS) [-> LSTM(UNITS) if LAYERS = 2] -> Dense(32, relu) -> Dense(1)
    scaling channels and target standardised with the TRAINING part only
    training Adam, MSE, early stopping on the last VAL_FRACTION of the training period (time ordered, no shuffle across it)

PROTOCOL (an LSTM fit is expensive, so ONE development hold-out instead of 4 folds):
    dev_holdout : train on the dev rows before the last fold of elf_common.time_folds(4), predict that last fold (~20% of dev)
                  -> choose the lookback here
    final       : train on all dev rows, predict the final test once
COMPARED, on exactly the same rows, with: persistence, ols_blend, LightGBM of 05, mean of the tuned 2D models of 10.

Outputs (results\20_lstm_sequence\): scores.csv, predictions_<config>_<split>.csv, history_<config>_L<lookback>_<split>.csv,
    report.txt, 01_rmse.png, 02_training_curves.png, 03_example_day.png  (+ leaderboard rows)
"""
import io
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")          # fewer TensorFlow log lines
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
CONFIGS = ["15x1", "15x4"]
LOOKBACKS = {"15x1": [16, 96], "60x1": [24, 168], "15x4": [16, 96]}   # bins: 15 min -> 4 h, 1 day | 60 min -> 1 day, 1 week
UNITS = 64
LAYERS = 1
DROPOUT = 0.0
BATCH = 256
MAX_EPOCHS = 40
PATIENCE = 5
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.10           # last 10% of the training period = early-stopping validation
SEED = C.RANDOM_STATE
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.3", "elf_common.py v1.3 or newer is needed (make_sequences)"
import tensorflow as tf
import keras

keras.utils.set_random_seed(SEED)
OUT = C.out_dir(__file__)
log = io.StringIO()


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


# ------------------------------------------------------------------------------------------------ data pipeline
def scaled_grid(A, pos_train, lookback):
    """Standardise every channel with the bins that the TRAINING windows can see (no information from later)."""
    last = int(np.max(pos_train))
    first = max(int(np.min(pos_train)) - lookback + 1, 0)
    seen = A[first:last + 1]
    mu, sd = np.nanmean(seen, axis=0), np.nanstd(seen, axis=0)
    sd[sd < 1e-6] = 1.0
    Z = (A - mu) / sd
    return np.nan_to_num(Z, nan=0.0).astype(np.float32)        # NaN rows are never inside a valid window anyway


def dataset(Z_tf, pos, y, lookback, shuffle):
    offs = tf.range(-lookback + 1, 1, dtype=tf.int64)
    ds = tf.data.Dataset.from_tensor_slices((pos.astype(np.int64), y.astype(np.float32)))
    if shuffle:
        ds = ds.shuffle(min(len(pos), 50_000), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH).map(lambda p, t: (tf.gather(Z_tf, p[:, None] + offs[None, :]), t),
                             num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model(lookback, n_ch):
    layers = [keras.Input(shape=(lookback, n_ch))]
    for i in range(LAYERS):
        layers.append(keras.layers.LSTM(UNITS, return_sequences=(i < LAYERS - 1), dropout=DROPOUT))
    layers += [keras.layers.Dense(32, activation="relu"), keras.layers.Dense(1)]
    m = keras.Sequential(layers)
    m.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss="mse")
    return m


def fit_predict_seq(S, tr_mask, pr_mask, label, max_epochs=MAX_EPOCHS):
    """Train on the samples tr_mask (last VAL_FRACTION of them = early-stopping validation), predict pr_mask."""
    L = S["lookback"]
    pos_tr, y_tr = S["pos"][tr_mask], S["y"][tr_mask]
    Z_tf = tf.constant(scaled_grid(S["A"], pos_tr, L))
    ym, ys = float(y_tr.mean()), float(y_tr.std())
    n_val = max(int(len(pos_tr) * VAL_FRACTION), 1)
    fit_p, fit_y = pos_tr[:-n_val], (y_tr[:-n_val] - ym) / ys
    val_p, val_y = pos_tr[-n_val:], (y_tr[-n_val:] - ym) / ys
    keras.utils.set_random_seed(SEED)
    model = build_model(L, S["A"].shape[1])
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)]
    t0 = time.time()
    h = model.fit(dataset(Z_tf, fit_p, fit_y, L, True), validation_data=dataset(Z_tf, val_p, val_y, L, False),
                  epochs=max_epochs, callbacks=cb, verbose=0)
    hist = pd.DataFrame(h.history)
    best = int(hist["val_loss"].idxmin()) + 1
    pred = model.predict(dataset(Z_tf, S["pos"][pr_mask], np.zeros(pr_mask.sum()), L, False), verbose=0).ravel() * ys + ym
    print(f"      {label}: {len(hist)} epochs (best {best}), {time.time() - t0:.0f} s, "
          f"train {len(fit_p):,} / val {n_val:,} / predict {pr_mask.sum():,}")
    return pred, hist


def preflight():
    """A few hundred samples, 1 epoch: catches TensorFlow / Keras version problems in seconds."""
    S = C.make_sequences("60x1", 24, verbose=False)
    m = np.zeros(len(S["pos"]), bool); m[:600] = True
    p = np.zeros(len(S["pos"]), bool); p[600:700] = True
    pred, _ = fit_predict_seq(S, m, p, "preflight", max_epochs=1)
    assert np.isfinite(pred).all() and len(pred) == 100


def reference_preds(name, split, index):
    """2D references on the same rows: persistence, ols_blend, LightGBM (05), mean of the tuned models (10)."""
    ref = pd.DataFrame(index=index)
    f05 = C.P.RESULTS_DIR / "05_baseline_models" / f"predictions_{name}_{'dev_oof' if split == 'dev_holdout' else 'final'}.csv"
    f10 = C.P.RESULTS_DIR / "10_tuning" / f"predictions_{name}_{'dev_oof' if split == 'dev_holdout' else 'final'}.csv"
    if f05.exists():
        b = pd.read_csv(f05, index_col=0, parse_dates=True)
        g = C.gbm_name()
        ref = ref.join(b[[c for c in ("persistence", "ols_blend", g) if c in b.columns]].rename(columns={g: f"{g}_05"}))
    if f10.exists():
        b = pd.read_csv(f10, index_col=0, parse_dates=True)
        if "mean_of_tuned" in b.columns:
            ref = ref.join(b[["mean_of_tuned"]].rename(columns={"mean_of_tuned": "best_2D_mean_of_tuned_10"}))
    return ref


# ------------------------------------------------------------------------------------------------ main
C.banner(f"20_lstm_sequence  |  configs {CONFIGS}  |  lookbacks {LOOKBACKS}  |  LSTM {LAYERS}x{UNITS}  |  "
         f"TensorFlow {tf.__version__}, Keras {keras.__version__}  |  elf_common v{C.VERSION}")
preflight()
print("   preflight OK")

rows, store, hists = [], {}, {}
for name in CONFIGS:
    c = C.cfg(name)
    Ls = LOOKBACKS[name]
    seqs = {L: C.make_sequences(name, L) for L in Ls}
    common = seqs[Ls[0]]["index"]
    for L in Ls[1:]:
        common = common.intersection(seqs[L]["index"])      # identical samples for every lookback
    dev, fin = C.split_dev_final(common, name)
    tr_i, ho_i = C.time_folds(int(dev.sum()), name, 4)[-1]  # the last fold = the development hold-out
    dev_idx = common[dev]
    ho_index, tr_index, fin_index = dev_idx[ho_i], dev_idx[tr_i], common[fin]
    say(f"\n[{name}] samples for all lookbacks {len(common):,} | dev-train {len(tr_index):,} -> dev-holdout {len(ho_index):,} "
        f"({ho_index.min():%Y-%m-%d} .. {ho_index.max():%Y-%m-%d}) | final {len(fin_index):,}")
    P = {"dev_holdout": pd.DataFrame(index=ho_index), "final": pd.DataFrame(index=fin_index)}
    for L in Ls:
        S = seqs[L]
        sidx = pd.Index(S["index"])
        for split, trn, prd in (("dev_holdout", tr_index, ho_index), ("final", dev_idx, fin_index)):
            pred, hist = fit_predict_seq(S, sidx.isin(trn), sidx.isin(prd), f"[{name}] L={L} {split}")
            P[split][f"lstm_L{L}"] = pd.Series(pred, index=sidx[sidx.isin(prd)])
            hist.to_csv(OUT / f"history_{name}_L{L}_{split}.csv", index=False)
            hists[(name, L, split)] = hist
    yser = pd.Series(seqs[Ls[0]]["y"], index=seqs[Ls[0]]["index"])
    for split in ("dev_holdout", "final"):
        D = P[split].join(reference_preds(name, split, P[split].index))
        D = D.dropna(axis=1, how="all").dropna()
        yy = yser.loc[D.index]
        D.assign(actual=yy).to_csv(OUT / f"predictions_{name}_{split}.csv")
        store[(name, split)] = (D, yy)
        for col in D.columns:
            m = C.metrics(yy, D[col])
            rows.append({"config": name, "split": split, "model": col, "rows": len(D), **m})
            if col.startswith("lstm"):
                C.log_result(__file__, name, col, split, yy, D[col], notes=f"3D raw windows, {LAYERS}x{UNITS}, no lags/rolling")
    S_ = pd.DataFrame([r for r in rows if r["config"] == name])
    say(S_.pivot(index="model", columns="split", values="RMSE")[["dev_holdout", "final"]].sort_values("dev_holdout").round(4).to_string())
    best_L = S_[(S_.split == "dev_holdout") & S_.model.str.startswith("lstm")].sort_values("RMSE")["model"].iloc[0]
    D, yy = store[(name, "final")]
    say(f"   lookback chosen on dev_holdout: {best_L}")
    for ref in [c for c in ("best_2D_mean_of_tuned_10", f"{C.gbm_name()}_05", "ols_blend") if c in D.columns]:
        bt = C.block_bootstrap(yy, D[best_L], D[ref], block=c["spd"], n_boot=N_BOOT)
        say(f"   {best_L} vs {ref} (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)

# ---------------------------------------------------------------- plots
cfgs = [c for c in CONFIGS if (c, "final") in store]
fig, ax = plt.subplots(1, len(cfgs), figsize=(5.5 * len(cfgs), 4.2))
for a, name in zip(np.atleast_1d(ax), cfgs):
    s = scores[(scores.config == name) & (scores.split == "final")].sort_values("RMSE", ascending=False)
    colors = ["#2a78d6" if m.startswith("lstm") else "#9a9a9a" for m in s.model]
    a.barh(s.model, s.RMSE, color=colors)
    a.set_xlim(s.RMSE.min() * 0.9, s.RMSE.max() * 1.02); a.set_title(f"{name} - final test"); a.set_xlabel("RMSE (kW)")
fig.suptitle("LSTM on raw 3D windows (blue) vs the 2D models and rules (grey)")
finish(fig, "01_rmse.png")

fig, ax = plt.subplots(1, len(cfgs), figsize=(5.5 * len(cfgs), 4))
for a, name in zip(np.atleast_1d(ax), cfgs):
    for (cf, L, split), h in hists.items():
        if cf == name and split == "dev_holdout":
            a.plot(h["loss"], label=f"L={L} train"); a.plot(h["val_loss"], ls="--", label=f"L={L} val")
    a.set_title(f"{name}: training curves (dev_holdout)"); a.set_xlabel("epoch"); a.set_ylabel("MSE (scaled)")
np.atleast_1d(ax)[-1].legend(fontsize=7)
finish(fig, "02_training_curves.png")

if cfgs:
    D, yy = store[(cfgs[0], "final")]
    day = D.loc["2010-03-03 05:00":"2010-03-04 01:00"]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(day.index, yy.loc[day.index], color="#222", lw=1.6, label="actual")
    for col in [c for c in day.columns if c.startswith("lstm") or c in ("best_2D_mean_of_tuned_10", f"{C.gbm_name()}_05")]:
        ax.plot(day.index, day[col], lw=1, label=col)
    ax.set_ylabel("kW"); ax.set_title(f"{cfgs[0]}: 3 March 2010 (final test)"); ax.legend(fontsize=8)
    finish(fig, "03_example_day.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
