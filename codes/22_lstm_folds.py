r"""
22_lstm_folds.py  -  the LSTM scored like every other model: 4 forward folds + final, on the v1.4 data
=========================================================================================================
Save as:  ELF_UCI_Household\codes\22_lstm_folds.py      Run: PowerShell (python -u).  About 40-90 min (CPU).
Needs:    01 (elf_common >= 1.4), tensorflow / keras (as 20, 21, 35).

WHY  20-21 scored the LSTM on ONE holdout (the last fold) and ran before the sub3 fix (v1.4). Here the same LSTM as 20
     (3D windows of 13 channels, LSTM 64 -> Dense 32 -> 1, Adam, MSE, early stopping on the last 10% of training) goes
     through C.run_protocol, exactly like LightGBM: 4 forward folds (dev_oof) + final fit on all development.
     LightGBM (05 settings) is refitted on the SAME rows (windows that touch a gap are dropped), so the comparison is fair.

RULE, WRITTEN BEFORE RUNNING
  Report the LSTM vs LightGBM change on dev_oof and final with the bootstrap CI, the error correlation, and the 50/50
  blend. Expectation (from 20-21): LSTM 3-15% behind, correlation ~0.9, blend within 1%.

Outputs (results\22_lstm_folds\): scores.csv, predictions_<config>_<split>.csv, report.txt  (+ leaderboard rows)
"""
import io
import os
import sys
import time

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
sys.path.insert(0, _HERE)

import numpy as np
import pandas as pd

import elf_common as C

# ------------------------------------------------------------------------------------------------ SETTINGS
CONFIGS = ["60x1", "15x1"]
LOOKBACK = {"15x1": 16, "60x1": 24, "15x4": 96}      # as 21 (chosen on the holdout in 20)
UNITS = 64
BATCH = 256
MAX_EPOCHS = 40
PATIENCE = 5
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.10
SEED = C.RANDOM_STATE
N_BOOT = 1000
OVERWRITE = False
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed"
import tensorflow as tf
import keras

OUT = C.out_dir(__file__)
log = io.StringIO()


def say(*a):
    print(*a, flush=True)
    print(*a, file=log)


def lstm_fp(A, L):
    """fit_predict for run_protocol: the rows carry the grid position of their window end in column 'pos'."""
    def dataset(Z_tf, pos, y, shuffle):
        offs = tf.range(-L + 1, 1, dtype=tf.int64)
        ds = tf.data.Dataset.from_tensor_slices((pos.astype(np.int64), y.astype(np.float32)))
        if shuffle:
            ds = ds.shuffle(min(len(pos), 50_000), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.batch(BATCH).map(lambda p, yy: (tf.gather(Z_tf, p[:, None] + offs[None, :]), yy),
                                 num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)

    def fp(Xa, ya, Xb):
        pa, pb = Xa["pos"].to_numpy(), Xb["pos"].to_numpy()
        seen = A[max(int(pa.min()) - L + 1, 0): int(pa.max()) + 1]
        mu, sd = np.nanmean(seen, axis=0), np.nanstd(seen, axis=0)
        sd[sd < 1e-6] = 1.0
        Z_tf = tf.constant(np.nan_to_num((A - mu) / sd, nan=0.0).astype(np.float32))
        ym, ys = float(np.mean(ya)), float(np.std(ya))
        yz = ((ya.to_numpy() - ym) / ys).reshape(-1, 1)
        nv = max(int(len(pa) * VAL_FRACTION), 1)
        keras.utils.set_random_seed(SEED)
        m = keras.Sequential([keras.Input(shape=(L, A.shape[1])), keras.layers.LSTM(UNITS),
                              keras.layers.Dense(32, activation="relu"), keras.layers.Dense(1)])
        m.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss="mse")
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)]
        t0 = time.time()
        h = m.fit(dataset(Z_tf, pa[:-nv], yz[:-nv], True), validation_data=dataset(Z_tf, pa[-nv:], yz[-nv:], False),
                  epochs=MAX_EPOCHS, callbacks=cb, verbose=0)
        print(f"      LSTM fit on {len(pa):,} rows: {len(h.history['loss'])} epochs, {time.time() - t0:.0f} s", flush=True)
        out = m.predict(dataset(Z_tf, pb, np.zeros((len(pb), 1)), False), verbose=0)
        return np.asarray(out).reshape(-1) * ys + ym
    return fp


if (OUT / "scores.csv").exists() and not OVERWRITE:
    print(f"{OUT / 'scores.csv'} exists. Set OVERWRITE = True to run again.")
    sys.exit()

C.banner(f"22_lstm_folds  |  configs {CONFIGS}  |  TensorFlow {tf.__version__}  |  elf_common v{C.VERSION}")
rows = []
for name in CONFIGS:
    t0 = time.time()
    L = LOOKBACK[name]
    S = C.make_sequences(name, L)
    idx = pd.DatetimeIndex(S["index"])
    y = pd.Series(S["y"].astype(float), index=idx)
    XP = pd.DataFrame({"pos": S["pos"]}, index=idx)
    d = C.make_dataset(name, verbose=False)
    X2 = d["X"].loc[idx]
    r_l = C.run_protocol(lstm_fp(S["A"], L), XP, y, name, label="LSTM", verbose=True)
    r_g = C.run_protocol(C.model_fp("gbm"), X2, y, name, label="LightGBM", verbose=False)
    print(f"   [{name}] both done ({time.time() - t0:.0f} s)", flush=True)
    for split, key in (("dev_oof", "oof"), ("final", "final")):
        D = pd.DataFrame({"lstm": r_l[key], "lgbm": r_g[key].reindex(r_l[key].index)}).dropna()
        D["blend_50_50"] = 0.5 * D.lstm + 0.5 * D.lgbm
        D["actual"] = y.reindex(D.index)
        D.to_csv(OUT / f"predictions_{name}_{split}.csv")
        for k in ("lstm", "lgbm", "blend_50_50"):
            rows.append({"config": name, "split": split, "model": k, "n": len(D), **C.metrics(D.actual, D[k])})
            C.log_result(__file__, name, k, split, D.actual, D[k], notes=f"4 folds, L={L}, same rows as the LSTM windows")
        if split == "final":
            DF = D
    T = pd.DataFrame([r for r in rows if r["config"] == name]).pivot(index="model", columns="split", values="RMSE")
    say(f"\n[{name}] RMSE (kW), lookback {L}\n" + T.round(4).to_string())
    for k in ("lstm", "blend_50_50"):
        bt = C.block_bootstrap(DF.actual, DF[k], DF.lgbm, block=d["cfg"]["spd"], n_boot=N_BOOT)
        say(f"   {k:12s} vs LightGBM (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")
    say(f"   error correlation LSTM vs LightGBM (final): {np.corrcoef(DF.actual - DF.lstm, DF.actual - DF.lgbm)[0, 1]:.3f}")
    say(f"   [{name}] done in {time.time() - t0:.0f} s")

pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False)
(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated", flush=True)
