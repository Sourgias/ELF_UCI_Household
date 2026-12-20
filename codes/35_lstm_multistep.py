r"""
35_lstm_multistep.py  -  LSTM for the next hour at 15-min resolution: one output per step, recursive or direct   (2026-12-16)
=========================================================================================================================
Save as:  ELF_UCI_Household\codes\35_lstm_multistep.py      Run: Spyder F5 or PowerShell.  Needs TensorFlow (as 20/21).
Time on CPU: roughly 60-100 min (12 LSTM trainings). Set STRATEGIES to fewer for a first look.
Needs 01 (elf_common >= 1.4); for the comparison also 33 (its saved predictions).

QUESTION (follow-up of 33): with an LSTM on raw sequences, which way of forecasting the 4 quarters of the next hour is best?
    mimo_P       ONE LSTM with 4 outputs (steps 1-4 at once)                       ("multi-input multi-output")
    recursive_P  a 1-step LSTM; its forecast is appended to the window and it runs again, 4 times
    direct_P     4 LSTMs, one per step (step 1 = the recursive 1-step model)
    mimo_all     as mimo_P, but the window has all 13 channels of 20/21 (sub-meterings, reactive, voltage ...):
                 possible WITHOUT recursion, because nothing has to be fed back
'_P' = the window holds only what a recursive model can feed back: the 15-min active power + time of day + weekday
(the same information as the 33 models). Window = the last LOOKBACK quarters (96 = 1 day).

MODEL: LSTM(UNITS) -> Dense(32, relu) -> Dense(n_out), Adam, MSE, early stopping on the last 10% of the training period;
channels and target standardised with the training part only. Protocol as 20/21: dev_holdout (last forward fold of the
development set) and final (train on all development rows, test once).
SCORES: RMSE per step, RMSE of the hour mean, error correlation between steps; on the common rows, the 33 models
(LightGBM / Ridge / ExtraTrees / mean_3, direct and recursive) next to the LSTMs; bootstrap of the main pairs.

Outputs (results\35_lstm_multistep\): scores.csv, predictions_<split>.csv, history_<strategy>_<split>.csv, report.txt,
    01_rmse_by_step.png  (+ leaderboard rows)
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
STEPS = 4
LOOKBACK = 96                     # quarters (1 day)
STRATEGIES = ["mimo_P", "recursive_P", "direct_P", "mimo_all"]
UNITS = 64
BATCH = 256
MAX_EPOCHS = 40
PATIENCE = 5
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.10
SEED = C.RANDOM_STATE
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed (sub3 standby fix)"
import tensorflow as tf
import keras

keras.utils.set_random_seed(SEED)
OUT = C.out_dir(__file__)
log = io.StringIO()
CFG = "15x4"
CH_P = ["active_mean", "tod_sin", "tod_cos", "dow_sin", "dow_cos"]
CH_ALL = C.SEQ_CHANNELS
COLORS = {"mimo_P": "#1e7f6a", "recursive_P": "#b85f12", "direct_P": "#9aa8b8", "mimo_all": "#7f77dd",
          "33_lgbm_direct": "#3a6fb0", "33_mean_3_direct": "#bdbdbd"}


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


# ------------------------------------------------------------------------------------------------ data
C.check_prepared()
b = C.load_table(C.bins_stem(15))
t = b.index
mod = t.hour * 60 + t.minute
GRID = pd.DataFrame({
    "active_mean": b["Global_active_power_mean"], "active_last": b["Global_active_power_last"],
    "active_max": b["Global_active_power_max"], "reactive_mean": b["Global_reactive_power_mean"],
    "voltage_mean": b["Voltage_mean"],
    "sub1_kw": b["Sub1_energy_kWh"] / 0.25, "sub2_kw": b["Sub2_energy_kWh"] / 0.25, "sub3_kw": b["Sub3_energy_kWh"] / 0.25,
    "unmet_kw": b["Unmetered_Load_mean"] * 60 / 1000.0,
    "tod_sin": np.sin(2 * np.pi * mod / 1440.0), "tod_cos": np.cos(2 * np.pi * mod / 1440.0),
    "dow_sin": np.sin(2 * np.pi * t.dayofweek / 7.0), "dow_cos": np.cos(2 * np.pi * t.dayofweek / 7.0)}, index=t)
has = b["has_data"].fillna(0).to_numpy().astype(bool)
GRID.loc[~has, :] = np.nan
P = GRID["active_mean"].to_numpy(np.float64)
Y = np.column_stack([pd.Series(P).shift(-k).to_numpy() for k in range(1, STEPS + 1)])    # targets of origin O
win_ok = pd.Series(has.astype(np.int32)).rolling(LOOKBACK, min_periods=LOOKBACK).sum().to_numpy() == LOOKBACK
valid = win_ok & np.isfinite(Y).all(axis=1)
POS = np.where(valid)[0]                        # origins = last bin of each window
IDX = t[POS]
dev, fin = C.split_dev_final(IDX, CFG)
dev_pos = np.where(dev)[0]
tr_last, te_last = C.time_folds(len(dev_pos), CFG)[-1]
SPLITS = {"dev_holdout": (dev_pos[tr_last], dev_pos[te_last]), "final": (dev_pos, np.where(fin)[0])}


def calendar_scaled(times, mu, sd, channels):
    """Scaled calendar channels of future quarters (known in advance), in the order of `channels`."""
    m = times.hour * 60 + times.minute
    raw = {"tod_sin": np.sin(2 * np.pi * m / 1440.0), "tod_cos": np.cos(2 * np.pi * m / 1440.0),
           "dow_sin": np.sin(2 * np.pi * times.dayofweek / 7.0), "dow_cos": np.cos(2 * np.pi * times.dayofweek / 7.0)}
    return {c: (np.asarray(raw[c]) - mu[i]) / sd[i] for i, c in enumerate(channels) if c in raw}


# ------------------------------------------------------------------------------------------------ LSTM pieces (as 20)
def scaled_grid(A, pos_train):
    last = int(np.max(pos_train))
    first = max(int(np.min(pos_train)) - LOOKBACK + 1, 0)
    seen = A[first:last + 1]
    mu, sd = np.nanmean(seen, axis=0), np.nanstd(seen, axis=0)
    sd[sd < 1e-6] = 1.0
    return np.nan_to_num((A - mu) / sd, nan=0.0).astype(np.float32), mu, sd


def dataset(Z_tf, pos, y, shuffle):
    offs = tf.range(-LOOKBACK + 1, 1, dtype=tf.int64)
    ds = tf.data.Dataset.from_tensor_slices((pos.astype(np.int64), y.astype(np.float32)))
    if shuffle:
        ds = ds.shuffle(min(len(pos), 50_000), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH).map(lambda p, yy: (tf.gather(Z_tf, p[:, None] + offs[None, :]), yy),
                             num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model(n_ch, n_out):
    m = keras.Sequential([keras.Input(shape=(LOOKBACK, n_ch)), keras.layers.LSTM(UNITS),
                          keras.layers.Dense(32, activation="relu"), keras.layers.Dense(n_out)])
    m.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss="mse")
    return m


def train(channels, tr_rows, steps, label, max_epochs=MAX_EPOCHS):
    """Train on origins tr_rows; targets = steps (list of step numbers). Returns model, Z, mu, sd, ym, ys, history."""
    A = GRID[channels].to_numpy(np.float32)
    pos_tr = POS[tr_rows]
    Z, mu, sd = scaled_grid(A, pos_tr)
    y = Y[pos_tr][:, [k - 1 for k in steps]]
    ym, ys = float(P[pos_tr].mean()), float(np.nanstd(P[pos_tr]))
    yz = (y - ym) / ys
    n_val = max(int(len(pos_tr) * VAL_FRACTION), 1)
    Z_tf = tf.constant(Z)
    keras.utils.set_random_seed(SEED)
    model = build_model(len(channels), len(steps))
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)]
    t0 = time.time()
    h = model.fit(dataset(Z_tf, pos_tr[:-n_val], yz[:-n_val], True),
                  validation_data=dataset(Z_tf, pos_tr[-n_val:], yz[-n_val:], False),
                  epochs=max_epochs, callbacks=cb, verbose=0)
    hist = pd.DataFrame(h.history)
    print(f"      {label}: {len(hist)} epochs (best {int(hist['val_loss'].idxmin()) + 1}), {time.time() - t0:.0f} s")
    return dict(model=model, Z=Z, Z_tf=Z_tf, mu=mu, sd=sd, ym=ym, ys=ys, hist=hist, channels=channels)


def predict_direct(M, te_rows):
    pos = POS[te_rows]
    out = M["model"].predict(dataset(M["Z_tf"], pos, np.zeros((len(pos), 1)), False), verbose=0)
    return np.asarray(out).reshape(len(pos), -1) * M["ys"] + M["ym"]


def predict_recursive(M, te_rows):
    """1-step model; each forecast (scaled as the active-power channel) is appended with the known calendar."""
    pos = POS[te_rows]
    W = C.windows(M["Z"], pos, LOOKBACK).astype(np.float32)
    ch = M["channels"]
    i_p = ch.index("active_mean")
    preds = []
    for k in range(1, STEPS + 1):
        p = np.asarray(M["model"].predict(W, verbose=0, batch_size=1024)).reshape(-1) * M["ys"] + M["ym"]
        preds.append(p)
        if k == STEPS:
            break
        new = np.zeros((len(pos), len(ch)), np.float32)
        new[:, i_p] = (p - M["mu"][i_p]) / M["sd"][i_p]
        for c_, v in calendar_scaled(t[pos] + np.timedelta64(15 * k, "m"), M["mu"], M["sd"], ch).items():
            new[:, ch.index(c_)] = v
        W = np.concatenate([W[:, 1:, :], new[:, None, :]], axis=1)
    return np.column_stack(preds)


def preflight():
    m = np.arange(600)
    p = np.arange(600, 700)
    M = train(CH_P, m, [1], "preflight", max_epochs=1)
    r = predict_recursive(M, p)
    assert r.shape == (100, STEPS) and np.isfinite(r).all()


# ------------------------------------------------------------------------------------------------ main
C.banner(f"35_lstm_multistep  |  {STEPS} steps of 15 min  |  lookback {LOOKBACK}  |  strategies {STRATEGIES}  |  "
         f"origins {len(POS):,}  |  TensorFlow {tf.__version__}, Keras {keras.__version__}  |  elf_common v{C.VERSION}")
preflight()
print("   preflight OK")
PRED = {}
for split, (tr_rows, te_rows) in SPLITS.items():
    te_idx = t[POS[te_rows]]
    for s in STRATEGIES:
        if s in ("mimo_P", "mimo_all"):
            M = train(CH_P if s == "mimo_P" else CH_ALL, tr_rows, list(range(1, STEPS + 1)), f"[{split}] {s}")
            PRED[(split, s)] = pd.DataFrame(predict_direct(M, te_rows), index=te_idx, columns=range(1, STEPS + 1))
            M["hist"].to_csv(OUT / f"history_{s}_{split}.csv", index=False)
        elif s == "recursive_P":
            M = train(CH_P, tr_rows, [1], f"[{split}] recursive_P (1-step model)")
            PRED[(split, s)] = pd.DataFrame(predict_recursive(M, te_rows), index=te_idx, columns=range(1, STEPS + 1))
            M["hist"].to_csv(OUT / f"history_{s}_{split}.csv", index=False)
            one_step = predict_direct(M, te_rows)[:, 0]
        elif s == "direct_P":
            cols = {}
            for k in range(1, STEPS + 1):
                if k == 1 and "recursive_P" in STRATEGIES:
                    cols[1] = one_step
                    continue
                Mk = train(CH_P, tr_rows, [k], f"[{split}] direct_P step {k}")
                cols[k] = predict_direct(Mk, te_rows)[:, 0]
            PRED[(split, s)] = pd.DataFrame(cols, index=te_idx)[list(range(1, STEPS + 1))]

# ------------------------------------------------------------------------------------------------ scores
f33 = {sp: C.P.RESULTS_DIR / "33_recursive" / f"predictions_{'dev_oof' if sp == 'dev_holdout' else 'final'}.csv"
       for sp in SPLITS}
rows = []
for split, (tr_rows, te_rows) in SPLITS.items():
    idx = t[POS[te_rows]]
    act = pd.DataFrame(Y[POS[te_rows]], index=idx, columns=range(1, STEPS + 1))
    D = {s: PRED[(split, s)] for s in STRATEGIES}
    if f33[split].exists():
        r = pd.read_csv(f33[split], index_col=0, parse_dates=True)
        for m in ("lgbm", "ridge", "extratrees", "mean_3"):
            for st in ("direct", "recursive"):
                cols = [f"{m}_{st}_{k}" for k in range(1, STEPS + 1)]
                if all(c in r.columns for c in cols):
                    D[f"33_{m}_{st}"] = r[cols].set_axis(range(1, STEPS + 1), axis=1)
    common = act.index
    for v in D.values():
        common = common.intersection(v.index)
    act = act.loc[common]
    out = pd.DataFrame(index=common)
    for k in range(1, STEPS + 1):
        out[f"actual_{k}"] = act[k]
    out["actual_hour"] = act.mean(axis=1)
    for name, v in D.items():
        v = v.loc[common]
        for k in range(1, STEPS + 1):
            out[f"{name}_{k}"] = v[k]
            rows.append({"split": split, "model": name, "target": f"step {k}", "rows": len(common), **C.metrics(act[k], v[k])})
        out[f"{name}_hour"] = v.mean(axis=1)
        rows.append({"split": split, "model": name, "target": "hour mean", "rows": len(common),
                     **C.metrics(out["actual_hour"], out[f"{name}_hour"])})
        if split == "final" and not name.startswith("33_"):
            C.log_result(__file__, "15x4", f"lstm_{name}_step{STEPS}", split, act[STEPS], v[STEPS],
                         notes=f"LSTM, lookback {LOOKBACK}; '_P' = active power + calendar only")
    out.to_csv(OUT / f"predictions_{split}.csv")
    if split == "final":
        FIN = out
scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)

for split in SPLITS:
    T = scores[scores.split == split].pivot_table(index="model", columns="target", values="RMSE")
    T = T[[f"step {k}" for k in range(1, STEPS + 1)] + ["hour mean"]].sort_values(f"step {STEPS}")
    n = scores[scores.split == split].rows.iloc[0]
    say(f"\nRMSE (kW), {split} (common rows {n:,}; 33 = tree / linear models of script 33):\n" + T.round(4).to_string())

say("\nBootstrap (final, by day):")
pairs = [("recursive_P", "direct_P"), ("mimo_P", "direct_P"), ("mimo_P", "recursive_P"), ("mimo_all", "mimo_P"),
         ("mimo_P", "33_lgbm_direct"), ("mimo_all", "33_lgbm_direct")]
for a, b_ in pairs:
    if f"{a}_{STEPS}" in FIN.columns and f"{b_}_{STEPS}" in FIN.columns:
        for col, lab in ((str(STEPS), f"step {STEPS}"), ("hour", "hour mean")):
            bt = C.block_bootstrap(FIN[f"actual_{col}"], FIN[f"{a}_{col}"], FIN[f"{b_}_{col}"], block=96, n_boot=N_BOOT)
            say(f"   {a} vs {b_} ({lab}): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")

say("\nError correlation between steps (final): corr(e1, e2..e4)")
for s in STRATEGIES:
    E = np.column_stack([FIN[f"{s}_{k}"] - FIN[f"actual_{k}"] for k in range(1, STEPS + 1)])
    say(f"   {s:12s}: " + ", ".join(f"{np.corrcoef(E[:, 0], E[:, j])[0, 1]:+.2f}" for j in range(1, STEPS)))
if "33_lgbm_direct_1" in FIN.columns:
    for s in STRATEGIES:
        e1 = FIN[f"{s}_{STEPS}"] - FIN[f"actual_{STEPS}"]
        e2 = FIN[f"33_lgbm_direct_{STEPS}"] - FIN[f"actual_{STEPS}"]
        say(f"   error correlation {s} vs 33 LightGBM direct (step {STEPS}): {np.corrcoef(e1, e2)[0, 1]:.3f}")

fig, ax = plt.subplots(figsize=(8, 4.5))
s_ = scores[(scores.split == "final") & scores.target.str.startswith("step")]
for name in STRATEGIES + ["33_lgbm_direct", "33_mean_3_direct"]:
    d = s_[s_.model == name].sort_values("target")
    if len(d):
        ax.plot(range(1, STEPS + 1), d.RMSE, marker="o", color=COLORS.get(name, "#999999"),
                ls="--" if name.startswith("33_") else "-", label=name)
ax.set_xticks(range(1, STEPS + 1)); ax.set_xticklabels([f"+{15 * k}'" for k in range(1, STEPS + 1)])
ax.set_ylabel("RMSE (kW)"); ax.set_title("LSTM strategies (solid) vs the 33 models (dashed), final test"); ax.legend(fontsize=8)
finish(fig, "01_rmse_by_step.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
