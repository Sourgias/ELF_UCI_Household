r"""
01_build_dataset.py  -  raw file -> prepared bins (15 min and 60 min) + data quality report   (2026-12-01)
======================================================================================================
Save as:  ELF_UCI_Household\codes\01_build_dataset.py      Run: open in Spyder, F5.  About 1-2 minutes.

Reads data\raw\household_power_consumption.txt once and writes:
    data\prepared\bins_15min.(parquet|pkl)     complete 15-min grid: 8 series x 5 statistics, energy, filled_share, has_data
    data\prepared\bins_60min.(parquet|pkl)     the same at 60 min
    (since elf_common v1.4 these include the sub3 standby fix; the versions without it are saved as bins_<res>min_rawsub3
     when BUILD_RAW_SUB3_TOO = True)
    data\prepared\prepared_info.json         the settings the bins were built with
    results\01_build_dataset\data_quality.txt  what was removed / filled, rows per config, dev/final periods,
                                               naive scores (comparable with the old reports\elf_report.txt)
    results\01_build_dataset\data_quality.csv  the numbers of the table above
After this, every other script loads the prepared bins through elf_common (never the 133 MB raw file again).
"""
import io
import sys
from contextlib import redirect_stdout

try:
    _HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
except NameError:
    _HERE = __import__("os").getcwd()
sys.path.insert(0, _HERE)

import pandas as pd

import elf_common as C
import paths as P

# ------------------------------------------------------------------------------------------------ SETTINGS
RESOLUTIONS = [15, 60]            # bins to prepare (15x4 uses the 15-min bins)
OVERWRITE = False                 # True = rebuild the prepared bins even if they exist (they are rebuilt anyway when
                                  #        they were made with other settings, e.g. before the v1.4 sub3 fix)
CHECK_CONFIGS = list(C.CONFIGS)   # configs summarised in the report
BUILD_RAW_SUB3_TOO = True         # also save the bins WITHOUT the sub3 standby fix (for comparisons)
# -----------------------------------------------------------------------------------------------------------

OUT = C.out_dir(__file__)
log = io.StringIO()


def say(*a):
    print(*a)
    print(*a, file=log)


_info_f = P.PREPARED_DIR / "prepared_info.json"
_info = __import__("json").loads(_info_f.read_text()) if _info_f.exists() else {}
STALE = (not _info) or bool(_info.get("sub3_standby_fix")) != bool(C.SUB3_STANDBY_FIX)   # built with other settings -> rebuild
need = [r for r in RESOLUTIONS if OVERWRITE or STALE or not C.table_exists(C.bins_stem(r))]
C.banner(f"01_build_dataset  |  elf_common v{C.VERSION}  |  sub3 standby fix {C.SUB3_STANDBY_FIX}  |  "
         f"to build: {need or 'nothing (already there; OVERWRITE=False)'}")

raw_info = None
if need:
    minutes, raw_info = C.read_raw_minutes(sub3_standby_fix=False)
    f = minutes["filled"].values
    starts = (f[1:] == 1) & (f[:-1] == 0)                # stretches of consecutive invented minutes
    n_stretch = int(starts.sum() + f[0])
    if BUILD_RAW_SUB3_TOO:
        for r in need:
            path = C.save_table(C.build_bins(minutes, r), C.bins_stem(r, raw_sub3=True))
            say(f"saved {path.name} (without sub3 standby fix)")
    if C.SUB3_STANDBY_FIX:
        minutes, n_sb = C.apply_sub3_standby_fix(minutes)
        raw_info["sub3_standby_minutes"] = n_sb
    for r in need:
        b = C.build_bins(minutes, r)
        path = C.save_table(b, C.bins_stem(r))
        say(f"saved {path.name}: {len(b):,} bins on the grid, {int(b['has_data'].sum()):,} with complete data, {b.shape[1]} columns")
    del minutes
    C.save_json({"sub3_standby_fix": bool(C.SUB3_STANDBY_FIX), "sub3_standby_wh": C.SUB3_STANDBY_WH,
                 "common_version": C.VERSION, "raw_sub3_saved": bool(BUILD_RAW_SUB3_TOO),
                 "built": __import__("time").strftime("%Y-%m-%d %H:%M")}, P.PREPARED_DIR / "prepared_info.json")

# ------------------------------------------------------------------------------------------------ report
C.banner("DATA QUALITY")
if raw_info:
    say(f"raw rows {raw_info['rows_read']:,} | kept {raw_info['rows_kept']:,} after removing months {C.REMOVED_MONTHS} "
        f"({raw_info['first']} .. {raw_info['last']})")
    say(f"invented (forward-filled) minutes: {raw_info['filled_minutes']:,} ({raw_info['filled_pct']:.2f}%) in {n_stretch} stretches | "
        f"minutes where the sub-meters exceed the total: {raw_info['subs_exceed_total_pct']:.3f}%")
    if C.SUB3_STANDBY_FIX:
        say(f"sub3 standby fix: {raw_info['sub3_standby_minutes']:,} minutes with sub3 = 1 Wh moved to the unmetered load (total unchanged)")
else:
    say("(raw file not re-read: bins already prepared)")
say(f"final test period: from {C.FINAL_TEST_START} to the end of the data, the same for every config")

rows = []
for name in CHECK_CONFIGS:
    with redirect_stdout(io.StringIO()):
        d = C.make_dataset(name)
    X, Y, nv, info = d["X"], d["Y"], d["naive"], d["info"]
    dev, fin = C.split_dev_final(X.index, name)
    say(f"\n[{name}] {d['cfg']['res']} min bins, target = mean kW of the bin starting {d['cfg']['lead_min']} min after the row stamp")
    say(f"   rows {len(X):,} | features {X.shape[1]} | development {dev.sum():,} ({X.index[dev].min()} .. {X.index[dev].max()}) | "
        f"final test {fin.sum():,} ({X.index[fin].min()} .. {X.index[fin].max()})")
    say(f"   target bins containing invented minutes: dev {int(info['filled_target'][dev].sum()):,} | final {int(info['filled_target'][fin].sum()):,}")
    for part, m in (("dev", dev), ("final", fin)):
        for col in nv.columns:
            ok = nv[col][m].notna().values
            s = C.metrics(Y["active"][m][ok], nv[col][m][ok])
            rows.append({"config": name, "split": part, "forecast": col, "rows": int(ok.sum()), **{k: round(v, 4) for k, v in s.items()}})

tab = pd.DataFrame(rows)
say("\nNAIVE FORECASTS (no training) - the floor every model must beat")
say(tab.to_string(index=False))
say("\n(old pipeline, 15 min x 1, test 2010-01-31 14:00 on: persistence RMSE 0.4887, MAE 0.2769, R2 0.6456 -> should be very close)")

tab.to_csv(OUT / "data_quality.csv", index=False)
(OUT / "data_quality.txt").write_text(log.getvalue(), encoding="utf-8")
print(f"\nSaved: {OUT / 'data_quality.txt'}\n       {OUT / 'data_quality.csv'}")
