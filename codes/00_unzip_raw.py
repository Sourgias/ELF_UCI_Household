r"""
00_unzip_raw.py  -  unzip the raw UCI file after cloning from GitHub   (2026-12-20)
-----------------------------------------------------------------------------------
Save as:  ELF_UCI_Household\codes\00_unzip_raw.py      Run once: Spyder F5 or  python 00_unzip_raw.py

Why: GitHub refuses files over 100 MB, and household_power_consumption.txt is 133 MB.
The repo therefore keeps data\raw\household_power_consumption.zip (19 MB).
This script unzips it next to the zip. If the .txt is already there, it does nothing.
The prepared data (data\prepared\*.parquet) are already in the repo, so most scripts
run without this step; only 01_build_dataset.py needs the .txt.
"""
import os
import sys
import zipfile

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
sys.path.insert(0, _HERE)

import paths as P

ZIP_FILE = P.RAW_DIR / "household_power_consumption.zip"

if P.POWER_FILE.exists():
    print("Already there:", P.POWER_FILE)
elif not ZIP_FILE.exists():
    print("Zip not found:", ZIP_FILE)
else:
    with zipfile.ZipFile(ZIP_FILE) as z:
        z.extractall(P.RAW_DIR)
    print("Unzipped ->", P.POWER_FILE, f"({P.POWER_FILE.stat().st_size / 1e6:.0f} MB)")
