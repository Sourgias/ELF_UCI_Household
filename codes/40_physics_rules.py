r"""
40_physics_rules.py  -  which physical rules hold, how often do our forecasts break them, and does fixing that help?   (2026-12-08)
==============================================================================================================================
Save as:  ELF_UCI_Household\codes\40_physics_rules.py      Run: Spyder, F5.  Seconds (no training). Needs 01, 05, 30 (10 optional).

Works on the SAVED forecasts of: direct LightGBM and Ridge (05), mean of tuned 2D models (10), bottom-up and two-stage (30).
All rows = the rows that every one of them has (dev_oof rows of 30, and the final test).

RULES (every bound is computed from the DEVELOPMENT period only):
  R1 non_negative   active power is never below 0                         -> clip at 0
  R2 base_load      the house never drops below its always-on load        -> floor = 0.1% quantile of the dev target
  R3 sub_floor      total >= sub1 + sub2 + sub3 (they are parts of it)    -> floor = sum of the PREDICTED sub-meters (30, clipped >= 0)
                    (the true law, total >= MEASURED sub-meters, is checked on the data as 'sub_floor_true'; at prediction time
                     the future sub-meters are unknown, so the floor uses their forecasts and is only an estimate)
  R4 max_power      the main breaker limits the power                     -> cap = max of the dev target
  R5 ramp           the change from the last bin is physically limited    -> clip (forecast - persistence) to the 0.05% / 99.95% dev quantiles
  R6 apparent       S = V*I and S^2 = P^2 + Q^2                           -> checked on the data only (not a forecast correction)
  all_rules         R1..R5 applied together

For each forecast x rule: how often the forecast breaks the rule, how often the ACTUAL data break it (should be ~never),
and the RMSE change after the correction (dev_oof decides, final confirms; day-block bootstrap on the final test).

Outputs (results\40_physics_rules\): violations.csv, effect.csv, bounds.json, report.txt, 01_violations.png, 02_effect.png
"""
import io
import sys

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
BASE_LOAD_Q = 0.001          # R2: quantile of the dev target used as the always-on floor
RAMP_Q = (0.0005, 0.9995)    # R5: quantiles of the dev change (target - persistence)
N_BOOT = 1000
SHOW_PLOTS = True
DPI = 150
# -----------------------------------------------------------------------------------------------------------
OUT = C.out_dir(__file__)
log = io.StringIO()
GBM = C.gbm_name()
RULES = ["non_negative", "base_load", "sub_floor", "max_power", "ramp", "all_rules"]
COLORS = {"ACTUAL": "#222222", "direct_05": "#2a78d6", "ridge_05": "#9a9a9a", "best_2D_10": "#7f77dd", "two_stage": "#eb6834", "bottom_up": "#1baf7a"}


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


def load_forecasts(name, split):
    """All saved forecasts of a config on their common rows. split: 'dev_oof' | 'final'."""
    R = C.P.RESULTS_DIR
    f30 = R / "30_two_stage_bottom_up" / f"predictions_{name}_{split}.csv"
    if not f30.exists():
        raise FileNotFoundError(f"{f30} - run 30_two_stage_bottom_up.py first")
    b30 = pd.read_csv(f30, index_col=0, parse_dates=True)
    D = b30[["actual", "bottom_up", "two_stage"]].copy()
    parts = b30[["part_sub1", "part_sub2", "part_sub3"]]
    f05 = R / "05_baseline_models" / f"predictions_{name}_{split}.csv"
    if f05.exists():
        b = pd.read_csv(f05, index_col=0, parse_dates=True)
        g = next((c for c in ("lgbm", "histgb") if c in b.columns), None)          # LightGBM, or the sklearn fallback
        cols = {k: v for k, v in ((g, "direct_05"), ("ridge", "ridge_05"), ("persistence", "persistence")) if k in b.columns}
        D = D.join(b[list(cols)].rename(columns=cols), how="inner")
    f10 = R / "10_tuning" / f"predictions_{name}_{split}.csv"
    if f10.exists():
        b = pd.read_csv(f10, index_col=0, parse_dates=True)
        if "mean_of_tuned" in b.columns:
            D = D.join(b[["mean_of_tuned"]].rename(columns={"mean_of_tuned": "best_2D_10"}), how="inner")
    if "persistence" not in D.columns:
        D = D.join(C.make_dataset(name, verbose=False)["naive"][["naive_persistence"]].rename(columns={"naive_persistence": "persistence"}))
    D = D.join(parts, how="inner").dropna()
    d = C.make_dataset(name, verbose=False)                                   # MEASURED sub-meters of the target bin (kW)
    h = d["cfg"]["hours"]
    meas = (d["Y"][["sub1", "sub2", "sub3"]] / h).sum(axis=1).rename("measured_sub_sum")
    return D.join(meas, how="inner")


def bounds_from_dev(name):
    """All rule bounds from the development rows of the config (target and change)."""
    d = C.make_dataset(name, verbose=False)
    y, pers = d["Y"]["active"], d["naive"]["naive_persistence"]
    dev, _ = C.split_dev_final(y.index, name)
    ch = (y - pers)[dev]
    return {"base_load": float(y[dev].quantile(BASE_LOAD_Q)), "max_power": float(y[dev].max()),
            "ramp_low": float(ch.quantile(RAMP_Q[0])), "ramp_high": float(ch.quantile(RAMP_Q[1])),
            "dev_min": float(y[dev].min())}


def apply_rule(rule, p, D, bd):
    p = p.copy()
    sub_sum = D[["part_sub1", "part_sub2", "part_sub3"]].clip(lower=0).sum(axis=1)
    if rule in ("non_negative", "all_rules"):
        p = p.clip(lower=0)
    if rule in ("base_load", "all_rules"):
        p = p.clip(lower=bd["base_load"])
    if rule in ("sub_floor", "all_rules"):
        p = np.maximum(p, sub_sum)
    if rule in ("max_power", "all_rules"):
        p = p.clip(upper=bd["max_power"])
    if rule in ("ramp", "all_rules"):
        p = D["persistence"] + (p - D["persistence"]).clip(bd["ramp_low"], bd["ramp_high"])
    return p


def broken(rule, s, D, bd, tol=1e-9):
    """Share of rows where the series s breaks a rule (before any correction)."""
    sub_sum = D[["part_sub1", "part_sub2", "part_sub3"]].clip(lower=0).sum(axis=1)
    return {"non_negative": float((s < -tol).mean()), "base_load": float((s < bd["base_load"] - tol).mean()),
            "sub_floor": float((s < sub_sum - tol).mean()), "max_power": float((s > bd["max_power"] + tol).mean()),
            "ramp": float((((s - D["persistence"]) < bd["ramp_low"] - tol) | ((s - D["persistence"]) > bd["ramp_high"] + tol)).mean())}[rule]


# ------------------------------------------------------------------------------------------------ R6: apparent power on the data
C.banner(f"40_physics_rules  |  configs {CONFIGS}  |  elf_common v{C.VERSION}")
b15 = C.load_table(C.bins_stem(15))
b15 = b15[(b15.index < C.FINAL_TEST_START) & (b15["has_data"] == 1)]
Pm, Qm = b15["Global_active_power_mean"], b15["Global_reactive_power_mean"]
ratio = np.sqrt(Pm ** 2 + Qm ** 2) / (b15["Voltage_mean"] * b15["Global_intensity_mean"] / 1000.0)
say(f"R6 apparent power (15-min means, development): sqrt(P^2+Q^2)/(V*I) median {ratio.median():.3f} | within ±5%: "
    f"{100 * ((ratio - 1).abs() <= 0.05).mean():.1f}% | within ±10%: {100 * ((ratio - 1).abs() <= 0.10).mean():.1f}%")
say("   (current is rounded to 0.2 A in the raw file -> low loads scatter; the identity is a data check, P is what we forecast)")
pf = Pm / np.sqrt(Pm ** 2 + Qm ** 2)
say(f"   power factor P/S: median {pf.median():.3f}, 5% quantile {pf.quantile(0.05):.3f}")

# ------------------------------------------------------------------------------------------------ R1-R5 on the forecasts
vrows, erows, bounds, store = [], [], {}, {}
for name in CONFIGS:
    bd = bounds_from_dev(name)
    bounds[name] = bd
    say(f"\n[{name}] bounds from development: base load {bd['base_load']:.3f} kW (min {bd['dev_min']:.3f}) | max power "
        f"{bd['max_power']:.2f} kW | change from last bin in [{bd['ramp_low']:.2f}, {bd['ramp_high']:.2f}] kW")
    for split in ("dev_oof", "final"):
        D = load_forecasts(name, split)
        store[(name, split)] = D
        models = [c for c in ("direct_05", "ridge_05", "best_2D_10", "two_stage", "bottom_up") if c in D.columns]
        vrows.append({"config": name, "split": split, "series": "ACTUAL", "rule": "sub_floor_true",
                      "share_broken": float((D["actual"] < D["measured_sub_sum"] - 1e-9).mean())})
        for rule in RULES[:-1]:
            vrows.append({"config": name, "split": split, "series": "ACTUAL", "rule": rule, "share_broken": broken(rule, D["actual"], D, bd)})
            for m in models:
                vrows.append({"config": name, "split": split, "series": m, "rule": rule, "share_broken": broken(rule, D[m], D, bd)})
        for m in models:
            base = C.metrics(D["actual"], D[m])
            for rule in RULES:
                pc = apply_rule(rule, D[m], D, bd)
                mm = C.metrics(D["actual"], pc)
                row = {"config": name, "split": split, "model": m, "rule": rule, "rows": len(D), "rows_changed": int((pc != D[m]).sum()),
                       "RMSE_before": base["RMSE"], "RMSE_after": mm["RMSE"], "MAE_before": base["MAE"], "MAE_after": mm["MAE"],
                       "RMSE_change_pct": 100 * (mm["RMSE"] / base["RMSE"] - 1)}
                if split == "final" and row["rows_changed"] > 0:
                    bt = C.block_bootstrap(D["actual"], pc, D[m], block=C.cfg(name)["spd"], n_boot=N_BOOT)
                    row.update(ci_low=bt["ci_low"], ci_high=bt["ci_high"])
                erows.append(row)
                if rule == "all_rules":
                    C.log_result(__file__, name, f"{m}+physics", split, D["actual"], pc, notes="R1-R5 post-processing")

    V = pd.DataFrame([r for r in vrows if r["config"] == name and r["split"] == "final"])
    say("   share of FINAL-test rows that break each rule (ACTUAL = the measured data):")
    say((100 * V.pivot(index="series", columns="rule", values="share_broken")[RULES[:-1] + ["sub_floor_true"]]).round(3).to_string())
    say("   (sub_floor_true = total below the MEASURED sub-meters: the physical law itself, only for ACTUAL. ACTUAL breaking base_load /"
        " sub_floor shows how far those two estimated bounds are from being strict laws)")
    E = pd.DataFrame([r for r in erows if r["config"] == name])
    say("   RMSE change after the correction (%, negative = better):")
    say(E.pivot_table(index=["model", "rule"], columns="split", values="RMSE_change_pct")[["dev_oof", "final"]].round(3).to_string())
    best = E[(E.split == "final") & (E.rule == "all_rules")].set_index("model")
    for m, r in best.iterrows():
        ci = f"[{r.ci_low:+.2f}, {r.ci_high:+.2f}]" if pd.notna(r.get("ci_low", np.nan)) else "(nothing changed)"
        say(f"   {m:11s} + all rules (final): RMSE {r.RMSE_before:.4f} -> {r.RMSE_after:.4f} ({r.RMSE_change_pct:+.3f}%, 95% CI {ci}), "
            f"rows changed {r.rows_changed:,} of {r.rows:,}")

viol, eff = pd.DataFrame(vrows), pd.DataFrame(erows)
viol.to_csv(OUT / "violations.csv", index=False)
eff.to_csv(OUT / "effect.csv", index=False)
C.save_json(bounds, OUT / "bounds.json")

# ---------------------------------------------------------------- plots
fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5.5 * len(CONFIGS), 4.2), sharey=True)
for a, name in zip(np.atleast_1d(ax), CONFIGS):
    V = viol[(viol.config == name) & (viol.split == "final") & (viol.rule != "sub_floor_true")].pivot(index="rule", columns="series", values="share_broken").loc[RULES[:-1]]
    (100 * V).plot.bar(ax=a, width=0.8, legend=False, color=[COLORS.get(c, "#999") for c in V.columns])
    a.set_title(f"{name}: rows breaking each rule (final)"); a.set_ylabel("% of rows"); a.tick_params(axis="x", rotation=25)
np.atleast_1d(ax)[-1].legend(fontsize=7)
finish(fig, "01_violations.png")

fig, ax = plt.subplots(1, len(CONFIGS), figsize=(5.5 * len(CONFIGS), 4.2), sharey=True)
for a, name in zip(np.atleast_1d(ax), CONFIGS):
    E = eff[(eff.config == name) & (eff.split == "final")].pivot(index="rule", columns="model", values="RMSE_change_pct").loc[RULES]
    E.plot.bar(ax=a, width=0.8, legend=False, color=[COLORS.get(c, "#999") for c in E.columns])
    a.axhline(0, color="#999", lw=0.8); a.set_title(f"{name}: RMSE change after correction (final)")
    a.set_ylabel("%  (negative = better)"); a.tick_params(axis="x", rotation=25)
np.atleast_1d(ax)[-1].legend(fontsize=7)
finish(fig, "02_effect.png")

(OUT / "report.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved in {OUT}  |  leaderboard updated (model+physics rows)")
