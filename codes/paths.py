r"""
paths.py  -  where everything is  (2026-12-01, v2: + prepared data, results, leaderboard)
--------------------------------------------------
Save as:  ELF_UCI_Household\codes\paths.py

The project folder is found from the location of THIS file, so the whole project
folder can be moved or renamed and every script keeps working. No C:\... paths anywhere.

    ELF_UCI_Household\              <- PROJECT_DIR
        codes\paths.py              <- this file
        data\raw\                   <- RAW_DIR      (read only, never changed)
        data\prepared\              <- PREPARED_DIR (made by 01_build_dataset.py)
        results\<script>\           <- RESULTS_DIR  (one subfolder per numbered script)
        results\leaderboard.csv     <- LEADERBOARD  (one row per model x config x split)
        results\runs\               <- RUNS_DIR     (outputs of the OLD final pipeline, kept as reference)
        reports\, plots\, notes\, notebooks\, literature\, archive\

Environment variables (POWER_DATA, WEATHER_DATA, PRED_DIR, ELF_REPORTS, ELF_PLOTS) still override these
in the old final scripts, as before.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CODE_DIR = PROJECT_DIR / "codes"
RAW_DIR = PROJECT_DIR / "data" / "raw"
POWER_FILE = RAW_DIR / "household_power_consumption.txt"
WEATHER_FILE = RAW_DIR / "hourly_weather.csv"
PREPARED_DIR = PROJECT_DIR / "data" / "prepared"
RESULTS_DIR = PROJECT_DIR / "results"
LEADERBOARD = RESULTS_DIR / "leaderboard.csv"
RUNS_DIR = RESULTS_DIR / "runs"
REPORTS_DIR = PROJECT_DIR / "reports"
PLOTS_DIR = PROJECT_DIR / "plots"

if __name__ == "__main__":          # quick check: run this file in Spyder
    print("PROJECT_DIR:", PROJECT_DIR)
    for name, p in [("POWER_FILE", POWER_FILE), ("WEATHER_FILE", WEATHER_FILE), ("PREPARED_DIR", PREPARED_DIR),
                    ("RESULTS_DIR", RESULTS_DIR), ("RUNS_DIR", RUNS_DIR), ("REPORTS_DIR", REPORTS_DIR), ("PLOTS_DIR", PLOTS_DIR)]:
        print(f"{name:12s}:", p, "(found)" if p.exists() else "(not yet / NOT FOUND)")
