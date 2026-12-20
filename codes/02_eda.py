r"""
02_eda.py  -  what do the data look like?   (2026-12-01)
=======================================================
Save as:  ELF_UCI_Household\codes\02_eda.py      Run: open in Spyder, F5.  Under a minute. Needs 01_build_dataset.py first.

ONLY the development period is used (before elf_common.FINAL_TEST_START): we look at the data to make choices,
so the final test must stay unseen.

Questions and the plot that answers each (results\02_eda\):
    01_components.png        what makes up the load? total = sub1 (kitchen) + sub2 (laundry) + sub3 (water heater / AC) + unmetered
    02_daily_profile.png     average day of each component, weekdays vs weekend
    03_week_heatmap.png      hour x day-of-week of the total: is there a weekly routine?
    04_seasonality.png       monthly mean per year + temperature: is there a yearly cycle?
    05_autocorrelation.png   how much does the past tell about the next bin (15 / 60 min)? why is persistence strong
                             and "same time yesterday" weak?
    06_distribution.png      how is the load distributed (many low values, few spikes)? share of zero sub-meter bins
    07_temperature.png       daily load vs daily temperature: a first look at the weather question
    08_physics.png           physics check: apparent power V*I = sqrt(P^2 + Q^2), and sub-meters <= total
    eda_summary.txt          the numbers behind the plots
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
import paths as P

# ------------------------------------------------------------------------------------------------ SETTINGS
SHOW_PLOTS = True          # False = only save the PNG files (nothing pops up)
DPI = 150
# -----------------------------------------------------------------------------------------------------------

OUT = C.out_dir(__file__)
log = io.StringIO()
COL = {"total": "#222222", "sub1": "#2a78d6", "sub2": "#eb6834", "sub3": "#1baf7a", "unmetered": "#8a8a8a"}
NAMES = {"sub1": "sub1 kitchen", "sub2": "sub2 laundry", "sub3": "sub3 water heater / AC", "unmetered": "unmetered (rest)"}


def say(*a):
    print(*a)
    print(*a, file=log)


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.show() if SHOW_PLOTS else plt.close(fig)


def dev_only(b):
    b = b[(b.index < C.FINAL_TEST_START) & (b["has_data"] == 1)]
    return b


def components_kw(b, res):
    h = res / 60.0
    return pd.DataFrame({"total": b["Global_active_power_mean"],
                         "sub1": b["Sub1_energy_kWh"] / h, "sub2": b["Sub2_energy_kWh"] / h, "sub3": b["Sub3_energy_kWh"] / h,
                         "unmetered": b["Unmetered_Load_mean"] * 60 / 1000.0}, index=b.index)


b15 = dev_only(C.load_table(P.PREPARED_DIR / "bins_15min"))
b60 = dev_only(C.load_table(P.PREPARED_DIR / "bins_60min"))
k15, k60 = components_kw(b15, 15), components_kw(b60, 60)
C.banner(f"02_eda  |  development period only: {b15.index.min()} .. {b15.index.max()}  |  {len(b15):,} bins of 15 min")

# ---------------------------------------------------------------- 1. components
share = 100 * k15.mean() / k15["total"].mean()
zero = 100 * (k15 < 0.005).mean()
tab = pd.DataFrame({"mean kW": k15.mean(), "std kW": k15.std(), "share %": share, "p95 kW": k15.quantile(0.95), "zero bins %": zero}).round(3)
say("\n1. LOAD COMPONENTS (15-min bins, kW)\n" + tab.to_string())
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
parts = ["sub1", "sub2", "sub3", "unmetered"]
ax[0].bar([NAMES[p] for p in parts], share[parts], color=[COL[p] for p in parts])
ax[0].set_ylabel("share of the mean total load (%)"); ax[0].set_title("What makes up the load")
ax[0].tick_params(axis="x", rotation=15)
wk = k15.loc["2009-01-12":"2009-01-18"]
ax[1].stackplot(wk.index, *[wk[p] for p in parts], colors=[COL[p] for p in parts], labels=[NAMES[p] for p in parts], alpha=0.85)
ax[1].set_title("One week (12-18 Jan 2009), stacked"); ax[1].set_ylabel("kW"); ax[1].legend(fontsize=7, loc="upper left")
import matplotlib.dates as mdates
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
finish(fig, "01_components.png")

# ---------------------------------------------------------------- 2. daily profile
k15["weekend"] = k15.index.dayofweek >= 5
k15["tod"] = k15.index.hour + k15.index.minute / 60
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for i, (we, title) in enumerate(((False, "Weekdays"), (True, "Weekend"))):
    prof = k15[k15["weekend"] == we].groupby("tod")[["total"] + parts].mean()
    for c in ["total"] + parts:
        ax[i].plot(prof.index, prof[c], color=COL[c], lw=2 if c == "total" else 1.3, label=NAMES.get(c, c))
    ax[i].set_title(f"Average day - {title}"); ax[i].set_xlabel("hour of day"); ax[i].set_xticks(range(0, 25, 3))
ax[0].set_ylabel("kW"); ax[1].legend(fontsize=7)
finish(fig, "02_daily_profile.png")
pw = k15[~k15["weekend"]].groupby("tod")["total"].mean()
pe = k15[k15["weekend"]].groupby("tod")["total"].mean()
say(f"\n2. DAILY PROFILE  weekday peak {pw.max():.2f} kW at {pw.idxmax():.2f} h | weekend peak {pe.max():.2f} kW at {pe.idxmax():.2f} h | "
    f"night minimum {pw.min():.2f} kW")

# ---------------------------------------------------------------- 3. weekly heatmap
hm = k60.assign(dow=k60.index.dayofweek, hour=k60.index.hour).pivot_table(index="dow", columns="hour", values="total", aggfunc="mean")
fig, ax = plt.subplots(figsize=(12, 3.6))
im = ax.imshow(hm.values, aspect="auto", cmap="Blues")
ax.set_yticks(range(7)); ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("hour of day"); ax.set_title("Mean total load (kW) by day of week and hour")
fig.colorbar(im, ax=ax, label="kW")
finish(fig, "03_week_heatmap.png")

# ---------------------------------------------------------------- 4. seasonality
mon = k60["total"].groupby([k60.index.year, k60.index.month]).mean().unstack(0)
wx = C.build_weather(b60.index, 60)
tmon = wx["wx_temperature_2m"].groupby(b60.index.month).mean()
fig, ax = plt.subplots(figsize=(10, 4))
for y in mon.columns:
    ax.plot(mon.index, mon[y], marker="o", label=str(y))
ax.set_xticks(range(1, 13)); ax.set_xlabel("month"); ax.set_ylabel("mean load (kW)"); ax.set_title("Yearly cycle of the load")
ax2 = ax.twinx(); ax2.plot(tmon.index, tmon.values, color="#e34948", ls="--", label="temperature")
ax2.set_ylabel("mean temperature (°C)", color="#e34948")
ax.legend(fontsize=8, loc="upper center", ncol=4)
finish(fig, "04_seasonality.png")
say(f"\n4. SEASONALITY  highest month mean {mon.max().max():.2f} kW, lowest {mon.min().min():.2f} kW (ratio {mon.max().max() / mon.min().min():.1f}x)")

# ---------------------------------------------------------------- 5. autocorrelation (on the complete grid, so lags are true time lags)
def acf(s, lags):
    s = s - s.mean()
    return np.array([s.corr(s.shift(L)) for L in lags])


g15 = C.load_table(P.PREPARED_DIR / "bins_15min")
g15 = g15[g15.index < C.FINAL_TEST_START]["Global_active_power_mean"]
g60 = C.load_table(P.PREPARED_DIR / "bins_60min")
g60 = g60[g60.index < C.FINAL_TEST_START]["Global_active_power_mean"]
L15 = np.arange(1, 7 * 96 + 1)
L60 = np.arange(1, 7 * 24 + 1)
a15, a60 = acf(g15, L15), acf(g60, L60)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(L15 / 4, a15, color=COL["total"]); ax[0].set_title("Autocorrelation, 15-min bins")
ax[1].plot(L60, a60, color=COL["total"]); ax[1].set_title("Autocorrelation, 60-min bins")
for a in ax:
    a.set_xlabel("lag (hours)"); a.set_ylabel("correlation"); a.set_xticks(range(0, 169, 24)); a.axhline(0, color="#999", lw=0.8)
    for d in (24, 168):
        a.axvline(d, color="#e34948", ls=":", lw=1)
finish(fig, "05_autocorrelation.png")
say(f"\n5. AUTOCORRELATION  15 min: lag 1 (15 min) {a15[0]:.2f} | lag 4 (1 h) {a15[3]:.2f} | 1 day {a15[95]:.2f} | 1 week {a15[-1]:.2f}")
say(f"                    60 min: lag 1 (1 h) {a60[0]:.2f} | 1 day {a60[23]:.2f} | 1 week {a60[-1]:.2f}")
say("   -> the last bin carries far more information than the same time yesterday or last week (daily routine is weak)")

# ---------------------------------------------------------------- 6. distribution
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(k15["total"], bins=120, color=COL["total"]); ax[0].set_yscale("log")
ax[0].set_xlabel("total load, 15-min mean (kW)"); ax[0].set_ylabel("bins (log scale)"); ax[0].set_title("Distribution of the total load")
ax[1].bar([NAMES[p] for p in parts], zero[parts], color=[COL[p] for p in parts])
ax[1].set_ylabel("% of 15-min bins with (almost) zero"); ax[1].set_title("How often is each part off?"); ax[1].tick_params(axis="x", rotation=15)
finish(fig, "06_distribution.png")
q = k15["total"].quantile([0.5, 0.9, 0.99])
say(f"\n6. DISTRIBUTION  median {q[0.5]:.2f} kW | p90 {q[0.9]:.2f} | p99 {q[0.99]:.2f} | max {k15['total'].max():.2f} | "
    f"skewness {k15['total'].skew():.2f} (long right tail = spikes)")

# ---------------------------------------------------------------- 7. temperature
day = k60["total"].resample("D").mean().to_frame("load")
day["temp"] = wx["wx_temperature_2m"].resample("D").mean()
day = day.dropna()
r = day["load"].corr(day["temp"])
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(day["temp"], day["load"], s=8, alpha=0.5, color=COL["sub1"])
ax.set_xlabel("daily mean temperature (°C)"); ax.set_ylabel("daily mean load (kW)")
ax.set_title(f"Daily load vs temperature (r = {r:.2f})")
finish(fig, "07_temperature.png")
say(f"\n7. TEMPERATURE  daily correlation load-temperature r = {r:.2f} (heating season effect, mostly through the season itself)")

# ---------------------------------------------------------------- 8. physics checks
# apparent power: S = V*I must equal sqrt(P^2 + Q^2).  (Global_intensity is rounded to steps of 0.2 A in the raw file,
# so P alone often looks slightly larger than V*I when the power factor is ~1; the right check uses P and Q together.)
Pm, Qm = b15["Global_active_power_mean"], b15["Global_reactive_power_mean"]
S_vi = b15["Voltage_mean"] * b15["Global_intensity_mean"] / 1000.0
ratio = (np.sqrt(Pm ** 2 + Qm ** 2) / S_vi).clip(0.5, 1.5)
pf = (Pm / np.sqrt(Pm ** 2 + Qm ** 2))
subs_kw = (b15["Sub1_energy_kWh"] + b15["Sub2_energy_kWh"] + b15["Sub3_energy_kWh"]) / 0.25
excess = (subs_kw - b15["Global_active_power_mean"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(ratio.dropna(), bins=120, color=COL["sub3"]); ax[0].axvline(1, color="#e34948", ls="--")
ax[0].set_xlabel("√(P² + Q²) / (V·I)   (15-min means)"); ax[0].set_ylabel("bins")
ax[0].set_title("Physics: apparent power S² = P² + Q² ?")
ax[1].scatter(b15["Global_active_power_mean"], subs_kw, s=2, alpha=0.2, color=COL["sub2"])
m = float(b15["Global_active_power_mean"].max()); ax[1].plot([0, m], [0, m], color="#e34948", ls="--")
ax[1].set_xlabel("total P (kW)"); ax[1].set_ylabel("sum of sub-meters (kW)"); ax[1].set_title("Physics: sub-meters ≤ total ?")
finish(fig, "08_physics.png")
say(f"\n8. PHYSICS  √(P²+Q²)/(V·I): median {ratio.median():.3f}, within ±5% in {100 * ((ratio - 1).abs() <= 0.05).mean():.1f}% of the bins "
    f"(current is rounded to 0.2 A, so low loads scatter more)")
say(f"   power factor P/S median {pf.median():.3f} | bins with sub-meters > total: {100 * (excess > 1e-6).mean():.3f}%")
say("   -> two physics rules to use later: S² = P² + Q² (with S = V·I) and  total ≥ sum of the sub-meters (a hard lower bound)")

(OUT / "eda_summary.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved 8 plots + eda_summary.txt in {OUT}")
