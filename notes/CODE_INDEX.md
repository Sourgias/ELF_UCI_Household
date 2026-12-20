# ELF UCI Household — Κατάλογος κωδικών

> Τι κάνει κάθε script και πού βρίσκεται μετά την αναδιοργάνωση (2026-12-01).
> Δεδομένα: UCI *Individual household electric power consumption* (1 σπίτι, Sceaux, 1 λεπτό, Δεκ 2006 – Νοέ 2010:
> active / reactive power, voltage, intensity, Sub_metering_1/2/3) + ωριαίος καιρός (Open-Meteo).

---

## 0. Νέο pipeline (από 2026-12-01): `codes\` με αριθμούς

| # | Script | Τι κάνει |
|---|--------|----------|
| — | `elf_common.py` (v1.4) | Κοινή βάση για όλα: configs `15x1`, `60x1`, `15x4` · raw → λεπτά → bins σε πλήρες χρονικό πλέγμα · καιρός (causal) · 2D dataset (ίδια features με το παλιό τελικό) · σταθερό final test από 2010-02-01 με purge · folds μέσα στο dev · μετρικές (MAE, RMSE, R², CVRMSE, NRMSE, bias) · day-block bootstrap · `results\leaderboard.csv` · **v1.1:** `run_protocol()` (dev_oof + final για οποιοδήποτε μοντέλο), `ols_blend_forecast()` (σημείο αναφοράς) · **v1.2:** `model_fp()` (Ridge και LightGBM του 05) · **v1.3:** `make_sequences()`, `windows()` (3D παράθυρα για LSTM/CNN) · **v1.4:** διόρθωση αναμονής sub3 (`SUB3_STANDBY_FIX`), `bins_stem()`, `make_dataset(raw_sub3=True)` για την παλιά εκδοχή |
| 00 | `00_unzip_raw.py` | Μόνο μετά από clone από το GitHub: αποσυμπιέζει το `data\raw\household_power_consumption.zip` (το GitHub δεν δέχεται αρχεία > 100 MB). Χρειάζεται μόνο για το 01 |
| 01 | `01_build_dataset.py` | Διαβάζει μία φορά το raw και γράφει `data\prepared\bins_15min` / `bins_60min` (με τη διόρθωση sub3· χωρίς: `_rawsub3`) και `results\01_build_dataset\data_quality.txt` (κενά, γραμμές ανά config, περίοδοι dev/final, naive forecasts) |
| 02 | `02_eda.py` | Εξερεύνηση **μόνο στο development**: συνιστώσες φορτίου, ημερήσιο/εβδομαδιαίο προφίλ, εποχικότητα, autocorrelation, κατανομή, φορτίο-θερμοκρασία, physics checks → 8 plots + `eda_summary.txt` στο `results\02_eda\` |

| 03 | `03_naive_baselines.py` | 10 απλοί κανόνες χωρίς ML (persistence, μέσοι όροι, ίδια ώρα χθες/πέρσι την εβδομάδα, προφίλ εβδομάδας/μήνα, OLS blend). Επιλογή του καλύτερου στο dev_oof, αναφορά στο final · `best_baseline.json`, προβλέψεις, 3 plots, leaderboard |

| 04 | `04_lazy_predict.py` | Screening περίπου 25–40 μοντέλων με default ρυθμίσεις (Lazy Predict, ή δική μας εκδοχή αν το lazypredict αποτύχει). Train = 80% του development (15 min: οι 30k πιο πρόσφατες γραμμές), αξιολόγηση στο υπόλοιπο 20%. Σύγκριση με persistence και ols_blend στις ίδιες γραμμές → `lazy_<config>.csv/.png`, `lazy_top.json` |

| 05 | `05_baseline_models.py` | Η επίσημη αφετηρία: Ridge και LightGBM με σταθερές ρυθμίσεις (χωρίς tuning, χωρίς καιρό), πλήρες πρωτόκολλο (4 folds στο development + final). Σύγκριση με persistence/ols_blend, bootstrap, προβλέψεις για τα επόμενα scripts |

| 06 | `06_weather.py` | Βοηθάει ο καιρός; Ridge και LightGBM χωρίς καιρό / με 5 μεταβλητές καιρού / με + heating degrees και μέση θερμοκρασία 24 h, στις ίδιες γραμμές. Bootstrap στο dev_oof (απόφαση) και στο final (επιβεβαίωση), ανάλυση ανά μήνα και ώρα, importance |

| 10 | `10_tuning.py` | Tuning με Optuna για LightGBM, CatBoost, XGBoost, ExtraTrees (στη θέση των 10–13 του αρχικού σχεδίου). Μόνο στα 2 τελευταία folds του development, early stopping για τον αριθμό δέντρων, αποθήκευση σε `optuna.db` (συνεχίζει αν το ξανατρέξεις). Αξιολόγηση με το πλήρες πρωτόκολλο, σύγκριση με το LightGBM του 05 και μέσος όρος των tuned μοντέλων · `best_params.json` |
| 20 | `20_lstm_sequence.py` | LSTM σε **3D** παράθυρα (τελευταία L bins × 13 κανάλια, χωρίς lags/rolling), lookback 4 h / 1 μέρα (15 min) και 1 μέρα / 1 εβδομάδα (60 min). Ένα development holdout (επιλογή lookback) + final. Σύγκριση στις ίδιες γραμμές με persistence, ols_blend, LightGBM 05 και μέσο όρο tuned (10) |
| 21 | `21_lstm_hybrid.py` | Πιο έξυπνο στήσιμο για το LSTM, 4 εκδοχές στις ίδιες γραμμές: μόνο παράθυρο · στόχος η **διαφορά** από το «τώρα» · παράθυρο **+ static 2D features** (ίδια ώρα χθες/προχθές/πριν εβδομάδα, θερμοσίφωνας/unmetered χθες, ώρα/μέρα/αργία του στόχου) · και τα δύο. Μέσος όρος 2 seeds, holdout + final, σύγκριση με 20/05/10 |
| 22 | `22_lstm_folds.py` | Το LSTM του 20 (13 κανάλια, LSTM 64 → Dense 32) με το πλήρες πρωτόκολλο: 4 folds + final, στα δεδομένα v1.4, μαζί με LightGBM στις ίδιες γραμμές και 50/50. 60x1 και 15x1 |
| 30 | `30_two_stage_bottom_up.py` | Χρήση της δομής του φορτίου: ένα LightGBM (05) για κάθε κομμάτι (sub1 κουζίνα, sub2 πλυντήριο, sub3 θερμοσίφωνας/AC, unmetered), out-of-fold. **Bottom-up** = άθροισμα των κομματιών · **two-stage** = 2ο LightGBM με τα features + τις 4 προβλέψεις. Σύγκριση με direct (05), καλύτερο 2D (10), ols_blend, και πόσο προβλέψιμο είναι κάθε κομμάτι |
| 30b | `30b_bottom_up_groups.py` | Ιδέα GCA-BULF: ποια κομμάτια αξίζει να προβλέπονται χωριστά; bottom-up με ομάδες (sub3 + υπόλοιπο, sub3 + sub1 + υπόλοιπο, sub3 + sub2 + υπόλοιπο, όλα) vs direct, LightGBM 05, 15x1/60x1/15x4 |
| 31 | `31_bottom_up_plus.py` | Βελτίωση του bottom-up: κομμάτια με τις tuned ρυθμίσεις LightGBM/XGBoost του 10, ensemble ανά κομμάτι (μέσος όρος LightGBM+XGBoost), και blend με το καλύτερο 2D (βάρος από το development). Σύγκριση με το bottom-up του 05, το καλύτερο 2D και το direct |
| 32 | `32_reconciliation.py` | Reconciliation (Wickramasuriya et al. 2019): παίρνει τις έτοιμες προβλέψεις του 31 (σύνολο + 4 κομμάτια) και τις διορθώνει ώστε σύνολο = άθροισμα κομματιών, ζυγίζοντας με τη συνδιακύμανση των λαθών στο dev_oof. Μέθοδοι: bottom-up, OLS, WLS, MinT, MinT ανά ώρα, MinT χωρίς αρνητικά κομμάτια. Χωρίς εκπαίδευση μοντέλων |
| 33 | `33_recursive.py` | Μία ώρα μπροστά στα 15λεπτα: recursive (ένα μοντέλο 1 βήματος, ξαναπαίρνει τις δικές του προβλέψεις, 4 φορές) vs direct (4 μοντέλα, ένα ανά βήμα). Ίδια features και στα δύο (ιστορικό ενεργού ισχύος + ημερολόγιο). Ridge, LightGBM, ExtraTrees και ο μέσος όρος τους. RMSE ανά βήμα, μέσος της επόμενης ώρας, συσχέτιση λαθών μεταξύ βημάτων |
| 34 | `34_recursive_multi.py` | Recursive 1 ώρα μπροστά όπου προβλέπεται **κάθε** είσοδος: sub1–3 και unmetered με μοντέλα 1 βήματος (≥ 0), ενεργός = άθροισμα, άεργος με similar days ή μοντέλο, τάση persistence, ένταση από I = 1000·√(P²+Q²)/V. Εκδοχή «snap»: οι προβλέψεις sub κάτω από το όριο «αναμμένο» γίνονται 0 πριν ξαναμπούν ως είσοδος. Σύγκριση με direct και με παγωμένες εισόδους |
| 35 | `35_lstm_multistep.py` | LSTM για την επόμενη ώρα στα 15λεπτα (παράθυρο 1 μέρας): MIMO (ένα LSTM, 4 έξοδοι), recursive (LSTM 1 βήματος που ξαναπαίρνει την πρόβλεψή του), direct (ένα LSTM ανά βήμα) με ενεργό + ημερολόγιο, και MIMO με όλα τα 13 κανάλια. Σύγκριση στις ίδιες γραμμές με τα μοντέλα του 33 |
| 36 | `36_train_window.py` | Μαθαίνει καλύτερα το μοντέλο μόνο από πρόσφατα δεδομένα; LightGBM (05) με εκπαίδευση σε όλα, στα τελευταία 2 χρόνια / 1 χρόνο / 6 μήνες, ή σε όλα με βάρη που μειώνονται με την ηλικία (half-life 2 ή 1 χρόνος). Direct για 15x1, 60x1, 15x4 και bottom-up για 15x1 |
| 37 | `37_similar_days.py` | Similar days (analog ensemble, όπως το script 60 του grid-monitor-28): για κάθε στιγμή βρίσκει τις N πιο όμοιες στιγμές του παρελθόντος (μοτίβο της τελευταίας ώρας, ώρα της μέρας, τύπος μέρας) και προβλέπει τον μέσο όρο του τι ακολούθησε. Σύγκριση με το τελικό μοντέλο του 32: μόνο του, 50/50, βάρος από το dev_oof, και ως 2 νέα inputs στο LightGBM (stacking). 15x1 και 60x1 |
| 38 | `38_filled_targets.py` | Τα λεπτά που λείπουν από το raw συμπληρώθηκαν με την τελευταία τιμή (forward fill). (A) σκορ κάθε μοντέλου σε όλους τους στόχους και μόνο στους πραγματικούς (χωρίς συμπληρωμένα λεπτά): persistence, LightGBM, τελικό μοντέλο του 32. (B) LightGBM που δεν εκπαιδεύεται στις γραμμές με συμπληρωμένο στόχο vs σε όλες. 15x1, 60x1, 15x4 |
| 39 | `39_apne.py` | Βαθμολογεί τις αποθηκευμένες προβλέψεις του 32 (τελικό, best 2D, LightGBM 05, persistence) με το adjusted p-norm error (Haben et al. 2014): συγχωρεί λάθη χρονισμού 1–4 bins. Χωρίς εκπαίδευση |
| 40 | `40_physics_rules.py` | Φυσικοί κανόνες πάνω στις αποθηκευμένες προβλέψεις (χωρίς εκπαίδευση): μη αρνητικότητα, φορτίο βάσης, σύνολο ≥ sub-meters, μέγιστη ισχύς, ρυθμός μεταβολής (όρια μόνο από το development) + έλεγχος S² = P² + Q² στα δεδομένα. Πόσο συχνά τους παραβιάζει κάθε μοντέλο και τι κάνει η διόρθωση στο RMSE |
| 41 | `41_physics_informed.py` | Physics μέσα στην εκπαίδευση: μικρό νευρωνικό (MLP σε numpy, με έλεγχο gradients) στα 2D features. Παραλλαγές: χωρίς physics (direct, multi-task), soft physics (κομμάτια ≥ 0 + ποινή στο loss αν σύνολο ≠ άθροισμα κομματιών) και hard physics (σύνολο = άθροισμα μη αρνητικών κομματιών εκ κατασκευής). Σύγκριση με το bottom-up και το blend του 31, έλεγχος φυσικής συνέπειας |
| 50 | `50_nilm.py` | NILM: από τον κεντρικό μετρητή μόνο (ενεργός, άεργος, τάση, ένταση + ιστορικό, χωρίς sub-meters) εκτιμά τα 4 κομμάτια του **ίδιου** διαστήματος. Bins 15/60 λεπτών, realtime (μόνο παρελθόν) και offline (και μέλλον). Μοντέλα: share (συνήθη ποσοστά ανά ώρα/μέρα), LightGBM ανά κομμάτι, + προβολή ώστε τα κομμάτια να αθροίζουν στο μετρημένο σύνολο. Σκορ: RMSE, R², EA, F1 on/off, μερίδιο ενέργειας |
| 51 | `51_bottom_up_nilm.py` | Bottom-up για σπίτι **χωρίς** sub-meters: NILM εκπαιδευμένο μόνο στο 2007 (μετρητές για έναν χρόνο) δίνει «εικονικά sub-meters» από το 2008 και μετά. Συγκρίνει direct μόνο με τον κεντρικό μετρητή, + κομμάτια NILM ως features, bottom-up πάνω στα κομμάτια NILM, και τα πραγματικά sub-meters (ταβάνι). Μετρά πόσο από το κέρδος των sub-meters κρατάει το NILM |
| 60 | `60_quantiles.py` | Πιθανοτικές προβλέψεις: LightGBM με quantile loss (0,1/0,5/0,9) vs τελικό μοντέλο 32 + quantiles των λαθών του dev_oof ανά ώρα. Pinball loss, κάλυψη και πλάτος του διαστήματος 80% |
| 60b | `60b_conformal.py` | Βαθμονόμηση του διαστήματος 80% του quantile LightGBM με conformalized quantile regression (Romano et al. 2019): διεύρυνση Qhat από τα λάθη του dev_oof (μία τιμή ή ανά ώρα). Έλεγχος στο fold 4 και στο test: κάλυψη, πλάτος, interval score |
| 70 | `70_day_ahead.py` | Day-ahead: στις 00:00 πρόβλεψη των 24 ωρών της μέρας. Ένα LightGBM για όλες τις ώρες (η ώρα ως input) vs χθες, πριν εβδομάδα, 4 ίδιες μέρες, similar days, και LightGBM + μετρημένος καιρός (άνω όριο). Folds ανά μέρα |

Επόμενα (σχέδιο): · 05 baseline μοντέλα · 06 καιρός ·
10–13 μοντέλα 2D · 20–24 στήσιμο δεδομένων (3D/LSTM, MIMO) · 30 two-stage · 31 bottom-up · 40–41 physics · 50 NILM · 51 day-ahead · 90 report.

Οι κωδικες της ενότητας A παρακάτω είναι το **παλιό** τελικό pipeline: κρατιούνται ως σημείο αναφοράς και τρέχουν ακόμα.

## A. Τελικοί κωδικες (παλιό pipeline): `codes\`

Όλοι διαβάζουν τα paths από το `paths.py` (καμία διαδρομή `C:\...`). Ό,τι γράφουν πάει στο `results\runs\`,
τα reports στο `reports\` και τα plots στο `plots\`. Τα πρωτότυπα (με τις παλιές διαδρομές Desktop) είναι στο
`archive\original_paths_2026-12-01\`.

| # | Script | Τι κάνει | Τρέχει μόνο του; |
|---|--------|----------|------------------|
| 0 | `paths.py` | Ορίζει πού είναι όλα (data\raw, results\runs, reports, plots). Τρέξ' το για έλεγχο: όλα πρέπει να γράφουν *(found)*. | ναι |
| 1 | `bottom_up_final_v2.py` (v2.2) | **Το κύριο πείραμα.** Bottom-up: 4 tuned XGBoost (sub1, sub2, sub3, unmetered) → total = (sub1+sub2+sub3)/HOURS + unmetered. Το unmetered variant (base / extras / Huber / log1p / μέσος όρος) επιλέγεται με OOF RMSE μόνο στο dev. Συγκρίνει με Direct XGB, Direct+extras, Linear, Ridge, naive. Πρωτόκολλο: `MODE=dev` (tuning/επιλογή, το test δεν αγγίζεται), μετά `MODE=final` (test μία φορά, 5 seeds, block bootstrap). Ρυθμίσεις: `FREQ_MIN`, `HORIZON` (env vars). | ναι, αλλά συνήθως μέσω `run_all.py` |
| 2 | `run_all.py` | «Ένα κουμπί»: για κάθε (FREQ_MIN, HORIZON) τρέχει dev → final του `bottom_up_final_v2.py` σε ξεχωριστό process, γράφει logs και το `summary_all_configs.csv`. Configs που έχουν ήδη final test παραλείπονται. Τώρα έχει και τα 4 configs (60×1, 15×1, 15×4, 30×2), όλα ήδη έτοιμα. | ναι |
| 3 | `horizon_curve.py` | Πώς αλλάζει το κέρδος bottom-up vs direct με τον ορίζοντα (15 min, H = 1, 2, 4, 8). Τρέχει ό,τι λείπει και φτιάχνει `horizon_curve.png/.csv`. | ναι |
| 4 | `two_stage_final.py` | **Two-stage** με το ίδιο πρωτόκολλο: Stage 1 = XGBoost ανά sub-meter (OOF), Stage 2 = ένα XGBoost για το total με input τα base features + τις 3 προβλέψεις, μετά physics floor. Επαναχρησιμοποιεί τις παραμέτρους sub-meter του (1). `WEATHER=1` → προσθέτει 5 μεταβλητές καιρού (έξοδοι `_wx`). | μέσω `run_two_stage.py` |
| 5 | `run_two_stage.py` | «Ένα κουμπί» για το two-stage: dev → final ανά config, πίνακας Two-stage vs BU vs Direct (`summary_two_stage.csv`). | ναι |
| 6 | `run_weather_test.py` | Βοηθάει ο καιρός; Two-stage με και χωρίς καιρό (15×1, 15×4, 60×1), paired day-block bootstrap πρώτα στο dev και μετά στο final → `weather_effect_report.txt`. | ναι |
| 7 | `baselines.py` | Απλοί κανόνες χωρίς ML (persistence, ίδια θέση χθες / πέρσι την εβδομάδα, μέσος 4 ίδιων ημερών, προφίλ εβδομάδας…) για όλα τα configs, στις ίδιες γραμμές test. Γράφει `baselines_report.txt` και plots. Κάνει import το `elf_report.py`. | ναι |
| 8 | `clean_test_check.py` | Περίπου 3% του test είναι λεπτά που «εφευρέθηκαν» (forward fill σε κενά logger). Ξαναβαθμολογεί τις υπάρχουσες προβλέψεις χωρίς αυτές τις γραμμές και ελέγχει αν ισχύει ακόμη το BU < Two-stage < Direct. | ναι |
| 9 | `elf_report.py` | Το report: ξαναχτίζει το dataset όπως το pipeline (στόχοι, γραμμές, κενά, συνιστώσες φορτίου, naive, καιρός) και διαβάζει όλες τις προβλέψεις → `reports\elf_report.txt` + `elf_report_results.csv`. Χωρίς training. | ναι |

**Σειρά (αν ξαναγίνουν όλα από την αρχή):** `run_all` → `horizon_curve` → `run_two_stage` → `run_weather_test` →
`baselines` → `clean_test_check` → `elf_report`.

> Αλλαγές πέρα από τα paths: στο `run_all.py` το `CONFIGS` έχει και τα 4 configs (ήταν μόνο 30×2), και το
> `REDO_CONFIGS` άδειασε (ήταν `[(15, 4)]`, δηλαδή το επόμενο Run θα ξανάτρεχε όλο το 15×4).

---

## B. Ιστορικό: `archive\`  (δεν τρέχουν πια, έχουν διαδρομές `C:\Users\User\Desktop\...`)

### v1: Ιούλιος 2026 (22/7) · `archive\v1_v2_first_pipelines (Energy Load Forecasting)\`

**Προεπεξεργασία, `Code\data_preprocessing\`**, αλυσίδα από CSV σε CSV (κάθε βήμα διαβάζει το αρχείο του προηγούμενου):

| Σειρά | Script | Τι κάνει | Γράφει |
|---|---|---|---|
| 0 | `ELF_Data_Exploration.py` | Πρώτη ματιά στο raw .txt, μηνιαίοι μέσοι όροι | `monthly_averages.csv` |
| 1 | `removes_outlier_months.py` | Πετάει τους μήνες 2006-12, 2008-08, 2010-11 (ελλιπείς ή ανώμαλους) | `household_power_consumption_clean.csv`, `monthly_averages_clean.csv` |
| 2 | `energy_weather_merge.py` | Ενώνει τα λεπτά με τον καιρό (`weather.csv`) | `energy_weather_merged.csv` |
| 3 | `reshampling.py` | Resample σε 15 min και 1 h | `energy_weather_15min.csv`, `energy_weather_1hour.csv` |
| 4 | `seasonality.py` | Εποχικά features | `energy_weather_*_seasonality.csv` |
| 5 | `lags_rolling_means.py` | Lags και κινητοί μέσοι | `xgboost_ready_*.csv` |
| 6 | `time_features.py` | Χρονικά και κυκλικά features | `engineered_*.csv` |
| 7 | `rolling_std.py` | Rolling std | `engineered_v2_*.csv` |
| 8 | `data_normalization.py` | Split 70/15/15 και StandardScaler | `ann_{train,val,test}_scaled_*.csv`, `scaler_*.pkl` |

(Τα βήματα 4–7 είναι γραμμένα μία φορά για 15 min και μία για 1 h, αλλάζοντας χειροκίνητα το όνομα αρχείου· τώρα δείχνουν στο 1 h.)

**Μοντέλα 15 min, `Code\15min\`** (στόχος t+1, split 70/15/15):

| Script | Τι κάνει |
|---|---|
| `xgboost_without_time_features_15min.py` | XGBoost μόνο με lags/rolling (`xgboost_ready_15min.csv`) |
| `elf_xgboost_15min.py` | XGBoost με χρονικά features (`engineered_15min.csv`) |
| `elf_xgboost_with_time_features_15min.py` | Ίδιο σε `engineered_v2`, πετώντας στήλες με leakage (intensity, sub_metering του t) |
| `elf_xgboost_optuna_15min.py` | Το ίδιο με tuning Optuna |
| `elf_ann_15min.py` | ANN στα scaled train/val/test |
| `elf_ann_active_reactive_15min.py` | ANN με 2 εξόδους (active και reactive στο t+1) |
| `elf_ensemble_15min.py` | XGBoost + ANN 2 εξόδων, ensemble με δυναμικά βάρη |
| `elf_ensemble_grid_15min.py` | Ίδιο, με grid search βαρών |
| `grid_search_ensemble_single_15min.py` | XGBoost + ANN 1 εξόδου, βάρη με grid στο validation |
| `elf_15min_ensemble_with_reactive_lags.py` | Ensemble 1 εξόδου με lags reactive και power factor ως features |
| `elf_15min_ensemble_with_reactive_prediction.py` | Βήμα 1: πρόβλεψη reactive · βήμα 2: χρήση της ως feature για το active |

**Μοντέλα 1 h, `Code\1hour\`**: ίδιες ιδέες με resample 15→60 min: `elf_xgboost_1h.py`, `elf_1hour_ensemble_single.py`,
`elf_1hour_ensemble_double.py` (2 εξόδων), `elf_1hour_ensemble_with_reactive_lags.py`, `elf_1hour_ensemble_with_reactive_prediction.py`.

**Στη ρίζα του φακέλου:**
- `15min_DATA_LEAKAGE.py`: παλιό all-in-one (resample, καιρός, lags, XGBoost και ANN πολλαπλών εξόδων) **με leakage** (ο στόχος δεν είναι μετατοπισμένος). Κρατήθηκε ως παράδειγμα του λάθους.
- `previously_used_15min_code_FIXED.py`: το ίδιο, διορθωμένο (στόχος `shift(-1)`, δηλαδή t+1).

### v2: Αύγουστος 2026 (25–28/8) · `...\Code-2\`  (two-stage XGBoost + LSTM, toggles)

| Script | Τι κάνει |
|---|---|
| `15min_baseline.py`, `60min_baseline.py` | Naive vs Linear Regression (resample, lags, rolling) |
| `15min_GXboost_lstm1.py` | Two-stage: Stage 1 sub-meters (XGB), Stage 2 XGB + LSTM, meta-ensemble, καιρός, Optuna. **Το `15min_GXboost_lstm16.py` είναι ίδιο** (αλλάζει μόνο η ημερομηνία στο header, και τα δύο έχουν LOOKBACK=16) |
| `15min_GXboost_lstm1_no_weather.py` | Το ίδιο χωρίς καιρό |
| `better_tester.py` / `15_better_tester.py` | Ablation με toggles (`INCLUDE_WEATHER`, `INCLUDE_SUBMETER_STAGE`, `TUNE_LSTM`), LOOKBACK=1. Διαφέρουν μόνο στο `INCLUDE_WEATHER` (False / True) |
| `60min_toggles.py` | Το ίδιο pipeline με toggles στα 60 min |
| `physics_floor_test.py` | Δοκιμή του physics floor (κάτω όριο = άθροισμα sub-meters). **Το `physics floor test.py` είναι ακριβές αντίγραφο** |
| `reactive_as_feature.py` | Reactive power ως Stage 1.5 feature |
| `testing_ann_double_prediction.py` | ANN με 1 και με 2 εξόδους (active και reactive) μέσα στο ensemble |

### v3: Οκτώβριος – αρχές Νοεμβρίου 2026 · `archive\v3_bottom_up_development (code and data)\`

| Script | Τι κάνει |
|---|---|
| `cnn.py` (14/10) | Two-stage με XGBoost / 1D-CNN στο stage 2, meta-ensemble, physics floor, tuning με δικό μας PSO (NumPy) |
| `single_stage.py` (24/10) | Single-stage XGB + LSTM + meta (σύγκριση με το two-stage) |
| `buttom1.py` (25/10) | Πρώτο **bottom-up**: πρόβλεψη του unmetered φορτίου και άθροισμα με τα sub-meters |
| `bottom_up_main.py` (25/10) | Κύρια σύγκριση bottom-up vs two-stage vs direct, 5 seeds, bootstrap |
| `bottom_up_tests.py` (25/10) | «Ideas»: hurdle sub1/sub2, Huber, log1p, extra features, blends (`ideas_*`) |
| `bottom_up\bottom_up_final_v3.py` (4/11) | Ενδιάμεση εκδοχή του τελικού (το v2.2 είναι νεότερο και αυτό χρησιμοποιήθηκε) |
| `bottom_up\` τα υπόλοιπα | Αντίγραφα των τελικών scripts. Τα αποτελέσματα που υπήρχαν μόνο εδώ (15 min / 60 min) μεταφέρθηκαν στο `results\runs\` |

Στον ίδιο φάκελο μένουν και τα παλιά αποτελέσματα των παραπάνω (`comparison_results*.csv`, `ideas_*`, `plot1…7*`,
`final_*_60min_h1*.csv` χωρίς `_dev`/`_final`, δηλαδή από πριν το πρωτόκολλο dev/final).

---

## C. Αρχεία δεδομένων

| Αρχείο | Πού | Σημείωση |
|---|---|---|
| `household_power_consumption.txt` | `data\raw\` | Το raw UCI (133 MB). Μην αλλάζεις τίποτα εδώ. |
| `hourly_weather.csv` | `data\raw\` | Ωριαίος καιρός (το χρησιμοποιούν τα τελικά scripts) |
| `weather.csv` | `data\raw\` | Ο καιρός της v1 |
| `Datasets\*` (ενδιάμεσα, ~800 MB) | `archive\v1_v2_first_pipelines…\Datasets\` | Παράγονται από την αλυσίδα v1· μπορούν να ξαναφτιαχτούν |
| `energy_15min_clean.csv`, `final_stlf_dataset.csv` | `archive\loose_datasets\` | Χύμα στις Σπουδές (Μάιος 2026), UCI 15 min με lags / ωριαίο με καιρό |

## D. Διπλότυπα που βρέθηκαν

- `household_power_consumption.txt` και `hourly_weather.csv` υπήρχαν **2 φορές** (Datasets και code and data). Μετά από έλεγχο SHA-256 → `archive\DUPLICATE_delete_later\`.
- `ELF_15min_60min.ipynb`: ίδιο στις Σπουδές και στο code and data.
- `bottom_up_final_v2.py`, `run_two_stage.py`: ίδια σε ELF FINAL και code and data\bottom_up.
- Πολλά αποτελέσματα στο `code and data\bottom_up` ήταν ίδια με του ELF FINAL → `archive\DUPLICATE_delete_later\bottom_up\`.

## E. Δεν ανήκουν εδώ (δεν μετακινήθηκαν)

- `Desktop\energy_load_forecasting_15min*.ipynb`, `Desktop\output_v2\` → **Plegma** (δεδομένα 10 s).
- `code and data\01 build dataset.py` → **Plegma** (μπήκε στο `archive\not_this_project_plegma\`, γιατί ήταν μέσα σε φάκελο UCI).
- `final_script.py`, `laststep.py`, `local_test.py`, `thresholds.npy` στις Σπουδές → AML (food recognition).

| — | `rerun_v14.py` | Ξανατρέχει 03, 04, 05, 06, 10, 20, 21 στα δεδομένα v1.4 χωρίς παράθυρα γραφημάτων (νέα Optuna study, 20 και για 60x1). Κρατάει τα παλιά αποτελέσματα στο `results\_pre_v14\` |