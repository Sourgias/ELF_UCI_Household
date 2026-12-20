r"""
rerun_v14.py  -  run scripts 03-21 again on the corrected data (elf_common v1.4, sub3 standby fix), unattended
================================================================================================================
Save as:  ELF_UCI_Household\codes\rerun_v14.py      Run: PowerShell (python -u rerun_v14.py).  About 3-5 hours.

WHAT IT DOES
  1. Keeps the OLD results: copies results\<script>\ of every script below, and results\leaderboard.csv, to
     results\_pre_v14\ (only if that copy does not exist yet, so a second run never overwrites the first backup).
  2. Runs each script in its own Python process, from a temporary copy with three changes only:
        SHOW_PLOTS = False                (no plot window that waits to be closed)
        10_tuning: optuna_v14.db          (a NEW Optuna study; the old one was tuned on the old data)
        20_lstm_sequence: CONFIGS = ["60x1", "15x1", "15x4"]   (all three, as in the deck)
     The original scripts are not changed. Each script writes to its usual results\<script>\ folder and the leaderboard.
  3. Writes each script's console to results\<script>_console_v14.txt and goes on to the next one even if one fails.
  4. Prints a short summary at the end.
"""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths as P

# ------------------------------------------------------------------------------------------------ SETTINGS
SCRIPTS = ["03_naive_baselines.py", "04_lazy_predict.py", "05_baseline_models.py", "06_weather.py",
           "10_tuning.py", "20_lstm_sequence.py", "21_lstm_hybrid.py"]
EDITS = {
    "*": [(r"^SHOW_PLOTS\s*=\s*True", "SHOW_PLOTS = False")],
    "10_tuning.py": [(r"optuna\.db", "optuna_v14.db")],
    "20_lstm_sequence.py": [(r'^CONFIGS\s*=\s*\[.*\]', 'CONFIGS = ["60x1", "15x1", "15x4"]')],
}
BACKUP = P.RESULTS_DIR / "_pre_v14"
TMP = HERE / "_tmp_v14"
# -----------------------------------------------------------------------------------------------------------

BACKUP.mkdir(parents=True, exist_ok=True)
if P.LEADERBOARD.exists() and not (BACKUP / "leaderboard.csv").exists():
    shutil.copy2(P.LEADERBOARD, BACKUP / "leaderboard.csv")
TMP.mkdir(exist_ok=True)
env = dict(os.environ, PYTHONPATH=str(HERE) + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUNBUFFERED="1",
           MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")       # child prints UTF-8 (the Greek folder name), we decode UTF-8
try:
    sys.stdout.reconfigure(errors="replace")                 # never crash on a character the console cannot show
except Exception:
    pass
summary = []
for s in SCRIPTS:
    stem = Path(s).stem
    src = HERE / s
    if not src.exists():
        summary.append((s, "missing", 0))
        continue
    old = P.RESULTS_DIR / stem
    if old.exists() and not (BACKUP / stem).exists():
        shutil.copytree(old, BACKUP / stem)
    code = src.read_text(encoding="utf-8")
    for pat, rep in EDITS["*"] + EDITS.get(s, []):
        code, n = re.subn(pat, rep, code, flags=re.M)
    (TMP / s).write_text(code, encoding="utf-8")
    log = P.RESULTS_DIR / f"{stem}_console_v14.txt"
    print(f"\n{'=' * 100}\n>>> {s}   (console -> {log.name})\n{'=' * 100}", flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        pr = subprocess.Popen([sys.executable, "-u", str(TMP / s)], cwd=str(HERE), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in pr.stdout:
            print(line, end="", flush=True)
            f.write(line)
        pr.wait()
    summary.append((s, "ok" if pr.returncode == 0 else f"FAILED (code {pr.returncode})", time.time() - t0))

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{'=' * 100}\nSUMMARY (old results kept in {BACKUP})")
for s, st, sec in summary:
    print(f"   {s:28s} {st:22s} {sec / 60:6.1f} min")
