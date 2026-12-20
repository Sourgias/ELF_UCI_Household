r"""
41_physics_informed.py  -  physics INSIDE the training: a neural network that must respect the load structure   (2026-12-13)
==========================================================================================================================
Save as:  ELF_UCI_Household\codes\41_physics_informed.py      Run: Spyder, F5.  About 5-15 min (all configs, 2 seeds).
Needs 01 (elf_common >= 1.4); for the comparisons also 31 (predictions). No TensorFlow: the network is a small MLP written
in numpy (forward, backward, Adam), so every line of the loss is visible and the physics terms are explicit.

QUESTION: in 40 the physics rules were applied AFTER the forecast (post-processing) and helped only weak models.
Does it help to put the physics INTO the training?

PHYSICS USED (from the data, true in every minute of the dataset):
    P1  energy balance   total active power = sub1 + sub2 + sub3 + unmetered        (all in kW)
    P2  non-negativity   every part >= 0  (a meter cannot run backwards)

VARIANTS (same inputs = the 2D features of make_dataset, same MLP trunk 256 -> 128, same training):
    nn_direct   1 output: the total.                                     no physics   (reference network)
    nn_multi    5 outputs: total + 4 parts, all free (linear).           no physics, but multi-task (control: is it the
                                                                         extra targets or the physics that helps?)
    nn_soft<λ>  5 outputs: total (linear) + 4 parts (softplus >= 0).     SOFT physics: P2 hard, P1 as loss penalty
                loss = MSE(total) + ALPHA * MSE(parts) + λ * mean((total - sum(parts))^2)       forecast = total head
    nn_hard     4 outputs: parts (softplus >= 0), total = their sum.      HARD physics: P1 and P2 exact by construction
                loss = MSE(total) + ALPHA * MSE(parts)                   (= a bottom-up inside ONE network)
Every variant is trained with each seed in SEEDS; the forecast is the mean over the seeds.

PROTOCOL (as 20/21, neural nets are slow): dev_holdout = last forward fold of the development set (choice of the best
variant and of the blend weight), then final = train on all development rows, test once.
Early stopping on the last VAL_FRACTION of the training rows (in time order).
Compared on identical rows with 31: bu_05 (bottom-up with LightGBM parts), blend_bu_2D (best model of the project),
direct_05 (LightGBM). Plus blend_nn_bu = w * best NN + (1 - w) * blend_bu_2D, w chosen on dev_holdout.

PHYSICS CHECK of every forecast (final): mean |total - sum of parts| (kW), share of negative parts, share of rows where
the total is below the sum of the parts (rule R3 of 40).

Outputs (results\41_physics_informed\): scores.csv, physics.csv, parts_rmse.csv, predictions_<config>_<split>.csv,
    blend_weights.json, report.txt, 01_rmse.png, 02_physics.png  (+ leaderboard rows)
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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import elf_common as C

# ------------------------------------------------------------------------------------------------ SETTINGS
CONFIGS = ["60x1", "15x1", "15x4"]
SOFT_LAMBDAS = [0.3, 3.0]            # strength of the energy-balance penalty (in scaled units); one nn_soft variant each
VARIANTS = ["nn_direct", "nn_multi"] + [f"nn_soft{l:g}" for l in SOFT_LAMBDAS] + ["nn_hard"]
SEEDS = [42, 7]
HIDDEN = (256, 128)
ALPHA_PARTS = 0.5                    # weight of the part errors in the loss (multi, soft, hard)
BATCH = 512
MAX_EPOCHS = 40
PATIENCE = 5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
VAL_FRACTION = 0.10
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
assert C.VERSION >= "1.4", "elf_common.py v1.4 or newer is needed (sub3 standby fix)"
OUT = C.out_dir(__file__)
log = io.StringIO()
PARTS = ["sub1", "sub2", "sub3", "unmet"]
COLORS = {"nn_direct": "#9a9a9a", "nn_multi": "#b5b5b5", "nn_hard": "#1baf7a", "blend_nn_bu": "#7f77dd",
          "bu_05": "#5aa0d8", "blend_bu_2D": "#3a6fb0", "direct_05": "#d9d9d9"}


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


def kind_of(variant):
    return "soft" if variant.startswith("nn_soft") else variant[3:]


def lam_of(variant):
    return float(variant[len("nn_soft"):]) if variant.startswith("nn_soft") else 0.0


# ------------------------------------------------------------------------------------------------ the network (numpy)
def softplus(z):
    return np.logaddexp(0.0, z)


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def init_params(n_in, n_out, rng, out_bias):
    sizes = [n_in, *HIDDEN, n_out]
    W = [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
    W[-1] *= 0.1
    b = [np.zeros(s, np.float32) for s in sizes[1:]]
    b[-1] = np.asarray(out_bias, np.float32)
    return W + b


def forward(params, x):
    nL = len(params) // 2
    W, b = params[:nL], params[nL:]
    acts = [x]
    h = x
    for i in range(nL - 1):
        h = np.maximum(h @ W[i] + b[i], 0.0)
        acts.append(h)
    return h @ W[-1] + b[-1], acts


def heads(kind, o):
    """Raw outputs o -> (total, parts or None) in scaled units."""
    if kind == "direct":
        return o[:, 0], None
    if kind == "multi":
        return o[:, 0], o[:, 1:]
    if kind == "soft":
        return o[:, 0], softplus(o[:, 1:])
    parts = softplus(o)                                  # hard
    return parts.sum(axis=1), parts


def loss_and_grad_o(kind, lam, o, yt, yp):
    """Loss and dLoss/do for one batch. yt: total (n,), yp: parts (n, 4), all scaled."""
    n = len(yt)
    tot, parts = heads(kind, o)
    et = tot - yt
    loss = np.mean(et ** 2)
    g_tot = 2.0 * et / n
    g = np.zeros_like(o)
    if kind == "direct":
        g[:, 0] = g_tot
        return loss, g
    ep = parts - yp
    loss += ALPHA_PARTS * np.mean(ep ** 2) * 1.0
    g_parts = ALPHA_PARTS * 2.0 * ep / (n * ep.shape[1])
    if kind == "multi":
        g[:, 0], g[:, 1:] = g_tot, g_parts
        return loss, g
    if kind == "soft":
        gap = tot - parts.sum(axis=1)
        loss += lam * np.mean(gap ** 2)
        g_gap = lam * 2.0 * gap / n
        g[:, 0] = g_tot + g_gap
        g[:, 1:] = (g_parts - g_gap[:, None]) * sigmoid(o[:, 1:])
        return loss, g
    g[:] = (g_parts + g_tot[:, None]) * sigmoid(o)       # hard: total = sum(parts)
    return loss, g


def backward(params, acts, g_out):
    nL = len(params) // 2
    W = params[:nL]
    gW, gb = [None] * nL, [None] * nL
    d = g_out
    for i in range(nL - 1, -1, -1):
        gW[i] = acts[i].T @ d + WEIGHT_DECAY * W[i]
        gb[i] = d.sum(axis=0)
        if i > 0:
            d = (d @ W[i].T) * (acts[i] > 0)
    return gW + gb


def predict(params, kind, x, batch=8192):
    tot, parts = [], []
    for i in range(0, len(x), batch):
        t, p = heads(kind, forward(params, x[i:i + batch])[0])
        tot.append(t)
        parts.append(p if p is not None else np.full((len(t), 4), np.nan, np.float32))
    return np.concatenate(tot), np.concatenate(parts)


def train_net(kind, lam, Xf, yt, yp, seed, label, max_epochs=MAX_EPOCHS):
    """Adam with early stopping on the last VAL_FRACTION of the rows (time order). Returns the best params."""
    rng = np.random.default_rng(seed)
    n_val = max(int(len(Xf) * VAL_FRACTION), 1)
    xa, xv = Xf[:-n_val], Xf[-n_val:]
    ta, tv, pa = yt[:-n_val], yt[-n_val:], yp[:-n_val]
    mt, mp = float(ta.mean()), np.clip(pa.mean(axis=0), 1e-3, None)
    inv_sp = np.log(np.expm1(mp))                        # softplus(bias) = mean part at the start
    out_bias = {"direct": [mt], "multi": [mt, *mp], "soft": [mt, *inv_sp], "hard": list(inv_sp)}[kind]
    params = init_params(Xf.shape[1], len(out_bias), rng, out_bias)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
    best, best_params, wait, t0, ep_best = np.inf, None, 0, time.time(), 0
    for ep in range(1, max_epochs + 1):
        order = rng.permutation(len(xa))
        for i in range(0, len(order), BATCH):
            j = order[i:i + BATCH]
            o, acts = forward(params, xa[j])
            _, g = loss_and_grad_o(kind, lam, o, ta[j], pa[j])
            grads = backward(params, acts, g)
            step += 1
            for k, gk in enumerate(grads):
                m[k] = b1 * m[k] + (1 - b1) * gk
                v[k] = b2 * v[k] + (1 - b2) * gk * gk
                params[k] -= (LEARNING_RATE * (m[k] / (1 - b1 ** step)) / (np.sqrt(v[k] / (1 - b2 ** step)) + eps)).astype(np.float32)
        val = float(np.mean((predict(params, kind, xv)[0] - tv) ** 2))
        if not np.isfinite(val):
            break
        if val < best - 1e-6:
            best, best_params, wait, ep_best = val, [p.copy() for p in params], 0, ep
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    print(f"      {label}: {ep} epochs (best {ep_best}), {time.time() - t0:.0f} s")
    return best_params if best_params is not None else params


def fit_predict(variant, X, yt_kw, yp_kw, tr, pr, label, seeds=SEEDS, max_epochs=MAX_EPOCHS):
    """Train on rows tr, forecast rows pr (boolean masks). Returns total (kW) and parts (kW), mean over the seeds."""
    kind, lam = kind_of(variant), lam_of(variant)
    mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
    sd[sd < 1e-6] = 1.0
    Z = np.clip((X - mu) / sd, -8, 8).astype(np.float32)
    s = float(yt_kw[tr].std())                           # ONE scale for total and parts -> the sum stays a sum
    yt, yp = (yt_kw / s).astype(np.float32), (yp_kw / s).astype(np.float32)
    tot, parts = 0.0, 0.0
    for sd_ in seeds:
        params = train_net(kind, lam, Z[tr], yt[tr], yp[tr], sd_, f"{label} seed {sd_}", max_epochs)
        t, p = predict(params, kind, Z[pr])
        tot, parts = tot + t / len(seeds), parts + p / len(seeds)
    return tot * s, parts * s


def grad_check():
    """Numerical check of the hand-written gradients for every variant (tiny network, float64)."""
    global HIDDEN
    keep = HIDDEN
    HIDDEN = (5,)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((7, 4))
    yt, yp = rng.random(7) * 2, rng.random((7, 4)) * 0.5
    for variant in ["nn_direct", "nn_multi", "nn_soft1", "nn_hard"]:
        kind, lam = kind_of(variant), lam_of(variant)
        k_out = {"direct": 1, "multi": 5, "soft": 5, "hard": 4}[kind]
        params = [p.astype(np.float64) for p in init_params(4, k_out, rng, np.zeros(k_out))]
        params = [p + 0.3 * rng.standard_normal(p.shape) for p in params]
        o, acts = forward(params, x)
        _, g = loss_and_grad_o(kind, lam, o, yt, yp)
        grads = backward(params, acts, g)
        for k in range(len(params)):
            num = np.zeros_like(params[k])
            for idx in np.ndindex(params[k].shape):
                for sgn in (1, -1):
                    pp = [p.copy() for p in params]
                    pp[k][idx] += sgn * 1e-6
                    l, _ = loss_and_grad_o(kind, lam, forward(pp, x)[0], yt, yp)
                    num[idx] += sgn * l / 2e-6
            num += WEIGHT_DECAY * params[k] if k < len(params) // 2 else 0.0
            err = np.max(np.abs(num - grads[k])) / (np.max(np.abs(num)) + 1e-9)
            assert err < 1e-4, f"gradient check failed: {variant} param {k} rel.err {err:.2e}"
    HIDDEN = keep


# ------------------------------------------------------------------------------------------------ helpers
def refs(name, index):
    """bu_05, blend_bu_2D, direct_05 and the bu_05 parts (kW) from 31, on the given rows (dev_oof covers the holdout)."""
    out = pd.DataFrame(index=index)
    for split in ("dev_oof", "final"):
        f = C.P.RESULTS_DIR / "31_bottom_up_plus" / f"predictions_{name}_{split}.csv"
        if f.exists():
            b = pd.read_csv(f, index_col=0, parse_dates=True)
            cols = [c for c in ["bu_05", "blend_bu_2D", "direct_05"] + [f"part_05_{p}" for p in PARTS] if c in b.columns]
            b = b[cols].loc[b.index.intersection(index)]
            out = out.combine_first(b)
    return out.reindex(index)


def physics(tot, parts):
    if parts is None or np.isnan(parts).all():
        return {"gap_mean_kW": np.nan, "neg_parts_pct": np.nan, "total_below_parts_pct": np.nan}
    s = parts.sum(axis=1)
    return {"gap_mean_kW": float(np.mean(np.abs(tot - s))), "neg_parts_pct": float(100 * np.mean(parts < 0)),
            "total_below_parts_pct": float(100 * np.mean(tot < s - 1e-6))}


# ------------------------------------------------------------------------------------------------ main
C.banner(f"41_physics_informed  |  configs {CONFIGS}  |  variants {VARIANTS}  |  seeds {SEEDS}  |  MLP {HIDDEN} (numpy)  |  "
         f"elf_common v{C.VERSION}")
grad_check()
print("   gradient check OK (all variants)")

rows, phys_rows, part_rows, weights = [], [], [], {}
for name in CONFIGS:
    d = C.make_dataset(name)
    Xdf, Y, c = d["X"], d["Y"], d["cfg"]
    h = c["hours"]
    X = Xdf.to_numpy(np.float64)
    yt = Y["active"].to_numpy(np.float64)
    yp = np.column_stack([Y["sub1"] / h, Y["sub2"] / h, Y["sub3"] / h, Y["unmet"]]).astype(np.float64)
    dev, fin = C.split_dev_final(Xdf.index, name)
    dev_pos = np.where(dev)[0]
    tr_i, te_i = C.time_folds(len(dev_pos), name)[-1]
    masks = {"dev_holdout": (np.isin(np.arange(len(X)), dev_pos[tr_i]), np.isin(np.arange(len(X)), dev_pos[te_i])),
             "final": (dev, fin)}
    store = {}
    for split, (tr, pr) in masks.items():
        idx = Xdf.index[pr]
        D = pd.DataFrame(index=idx)
        PP = {}
        for variant in VARIANTS:
            t, p = fit_predict(variant, X, yt, yp, tr, pr, f"[{name}] {split} {variant}")
            D[variant] = t
            PP[variant] = p
        R = refs(name, idx)
        D = D.join(R[[c for c in ["bu_05", "blend_bu_2D", "direct_05"] if c in R.columns]])
        store[split] = (D, pd.Series(yt[pr], index=idx), PP, R, yp[pr])
        print(f"   [{name}] {split} done")

    # best NN variant and blend weight: dev_holdout only
    D, yy, PP, R, ypp = store["dev_holdout"]
    ok = D.dropna().index
    nn_rm = {v: C.metrics(yy[ok], D.loc[ok, v])["RMSE"] for v in VARIANTS}
    best_nn = min(nn_rm, key=nn_rm.get)
    if "blend_bu_2D" in D.columns and len(ok):
        grid = np.round(np.arange(0, 1.0001, 0.05), 2)
        rm = [C.metrics(yy[ok], w * D.loc[ok, best_nn] + (1 - w) * D.loc[ok, "blend_bu_2D"])["RMSE"] for w in grid]
        weights[name] = {"best_nn": best_nn, "w_nn": float(grid[int(np.argmin(rm))])}
        for split in store:
            D_ = store[split][0]
            D_["blend_nn_bu"] = weights[name]["w_nn"] * D_[best_nn] + (1 - weights[name]["w_nn"]) * D_["blend_bu_2D"]

    for split, (D, yy, PP, R, ypp) in store.items():
        D = D.dropna()
        yy = yy.loc[D.index]
        sel = np.asarray(store[split][0].index.isin(D.index))
        out = D.assign(actual=yy)
        for v in VARIANTS:
            if kind_of(v) != "direct":
                for k, p in enumerate(PARTS):
                    out[f"part_{v}_{p}"] = PP[v][sel, k]
        out.to_csv(OUT / f"predictions_{name}_{split}.csv")
        for col in D.columns:
            rows.append({"config": name, "split": split, "model": col, "rows": len(D), **C.metrics(yy, D[col])})
            if col.startswith(("nn_", "blend_nn")):
                C.log_result(__file__, name, col, split, yy, D[col], notes="physics-informed MLP (numpy); dev split = last fold")
        if split == "final":
            for v in VARIANTS:
                phys_rows.append({"config": name, "model": v, **physics(D[v].to_numpy(), PP[v][sel])})
                if kind_of(v) != "direct":
                    for k, p in enumerate(PARTS):
                        part_rows.append({"config": name, "model": v, "part": p,
                                          "RMSE_kW": C.metrics(ypp[sel, k], PP[v][sel, k])["RMSE"]})
            pr05 = R.loc[D.index, [f"part_05_{p}" for p in PARTS]] if all(f"part_05_{p}" in R.columns for p in PARTS) else None
            if pr05 is not None:
                phys_rows.append({"config": name, "model": "bu_05", **physics(D["bu_05"].to_numpy(), pr05.to_numpy())})
                for k, p in enumerate(PARTS):
                    part_rows.append({"config": name, "model": "bu_05 (LightGBM)", "part": p,
                                      "RMSE_kW": C.metrics(ypp[sel, k], pr05[f"part_05_{p}"])["RMSE"]})

    T = pd.DataFrame([r for r in rows if r["config"] == name])
    say(f"\n[{name}] RMSE (kW)  | dev_holdout rows {len(store['dev_holdout'][0].dropna()):,} | final {len(store['final'][0].dropna()):,}"
        f" | best NN on dev_holdout: {best_nn}" + (f" | blend weight on it: {weights[name]['w_nn']:.2f}" if name in weights else ""))
    say(T.pivot(index="model", columns="split", values="RMSE")[["dev_holdout", "final"]].sort_values("dev_holdout").round(4).to_string())
    Ph = pd.DataFrame([r for r in phys_rows if r["config"] == name]).set_index("model").drop(columns="config")
    say(f"   physics check (final): |total - sum(parts)| kW, % negative parts, % rows total < sum(parts)")
    say(Ph.round(4).to_string())
    D, yy = store["final"][0].dropna(), None
    yy = store["final"][1].loc[D.index]
    pairs = [(best_nn, "nn_direct"), (best_nn, "nn_multi"), ("nn_hard", "nn_multi"), (best_nn, "blend_bu_2D"),
             ("blend_nn_bu", "blend_bu_2D")]
    for a, b in pairs:
        if a in D.columns and b in D.columns and a != b:
            bt = C.block_bootstrap(yy, D[a], D[b], block=c["spd"], n_boot=N_BOOT)
            say(f"   {a} vs {b} (final): {bt['change_pct']:+.2f}%  95% CI {bt['ci_low']:+.2f} .. {bt['ci_high']:+.2f}")
    if "blend_bu_2D" in D.columns:
        e1, e2 = D[best_nn] - yy, D["blend_bu_2D"] - yy
        say(f"   error correlation {best_nn} vs blend_bu_2D (final): {np.corrcoef(e1, e2)[0, 1]:.3f}")

scores = pd.DataFrame(rows)
scores.to_csv(OUT / "scores.csv", index=False)
phys = pd.DataFrame(phys_rows)
phys.to_csv(OUT / "physics.csv", index=False)
parts_rmse = pd.DataFrame(part_rows)
if len(parts_rmse):
    parts_rmse.to_csv(OUT / "parts_rmse.csv", index=False)
    say("\nPart forecasts, RMSE (kW) on the final test:")
    for name in CONFIGS:
        pt = parts_rmse[parts_rmse.config == name].pivot(index="model", columns="part", values="RMSE_kW")[PARTS]
        say(f"[{name}]\n{pt.round(4).to_string()}")
C.save_json(weights, OUT / "blend_weights.json")

# ---------------------------------------------------------------- plots
cfgs = [c for c in CONFIGS if len(scores[scores.config == c])]
fig, ax = plt.subplots(1, len(cfgs), figsize=(5.5 * len(cfgs), 4.4))
for a, name in zip(np.atleast_1d(ax), cfgs):
    s = scores[(scores.config == name) & (scores.split == "final")].sort_values("RMSE", ascending=False)
    a.barh(s.model, s.RMSE, color=[COLORS.get(m, "#e0a040") for m in s.model])
    a.set_xlim(s.RMSE.min() * 0.95, s.RMSE.max() * 1.01); a.set_title(f"{name} - final test"); a.set_xlabel("RMSE (kW)")
fig.suptitle("Networks: no physics (grey), soft physics (orange), hard physics (green); references from 31 (blue)")
finish(fig, "01_rmse.png")

fig, ax = plt.subplots(1, len(cfgs), figsize=(5.5 * len(cfgs), 4.0))
for a, name in zip(np.atleast_1d(ax), cfgs):
    s = phys[(phys.config == name)].dropna(subset=["gap_mean_kW"])
    a.barh(s.model, s.total_below_parts_pct, color=[COLORS.get(m, "#e0a040") for m in s.model])
    a.set_title(f"{name} - final test"); a.set_xlabel("% rows: total < sum of predicted parts")
fig.suptitle("Physical consistency of the forecasts (0 = the energy balance holds)")
finish(fig, "02_physics.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated")
