# GreenTrade AI: 24-Hour Electricity Forecasting for Steel Plants

**AIE231 Neural Networks** course project, Alamein International University.
Framework: TensorFlow/Keras. Track: sequence forecasting (SimpleRNN, LSTM, GRU).


**New: generalized forecasting across industrial companies.** A cross-site shared neural model is trained on the steel dataset and 17 German companies, with six external companies held out. It needs only timestamps and energy or mean power. See [generalization results and how to run](docs/generalization.md).

**Status:** Data pipeline, baseline experiments, recurrent neural models,
tuning, ablations, multi-seed experiment logging, and the seven-screen scenario dashboard are implemented.



**Contents:**
[1. Overview](#1-overview-in-plain-words) ·
[2. Problem](#2-the-problem) ·
[3. Solution](#3-the-solution) ·
[4. Scope](#4-scope-of-this-course-project) ·
[5. Task](#5-task-definition) ·
[6. Dataset](#6-dataset) ·
[7. Method](#7-method-how-the-project-works) ·
[8. Repository](#8-repository-structure) ·
[9. Run it](#9-setup-and-run) ·
[10. Results](#10-results) ·
[11. Status](#11-project-status) ·
[12. Team](#12-team-contributions) ·
[13. Limitations](#13-limitations-and-ethics) ·
[14. AI tools](#14-ai-tools-statement) ·
[15. References](#15-references)

---

## 1. Overview in plain words

Steel plants use a huge amount of electricity, and the amount changes every hour
depending on furnaces, production lines and the day of the week. Today a plant
only learns its consumption **after** it has happened, when the bill arrives.

**GreenTrade AI** is a decision-support concept that lets a plant look one day
ahead. A neural network reads the **last 24 hours** of meter readings and
predicts the **next 24 hours** of electricity use. With that forecast, managers
can plan production, avoid expensive demand peaks and test saving or solar ideas
before spending money.

The full vision also covers carbon analysis and an export (CBAM) cost estimate
for plants that sell to the European Union. **This course project builds the
forecasting core** and an illustrative business-scenario dashboard; the latter is a prototype, not a measured or verified business result.

```
 last 24 h of readings        neural network         next 24 h forecast
 (96 readings, every     -->  SimpleRNN / LSTM  -->  (96 values of Usage_kWh)
  15 minutes)                 / GRU
                                                       |
                                                       v
                                    peak hours, saving and solar scenarios,
                                    cost and carbon scenario estimates
```

## 2. The problem

A plant can read yesterday's consumption from its meters, but it cannot see
tomorrow's. This causes three connected problems.

| Challenge | What happens | Impact |
|---|---|---|
| Operations and cost | Consumption changes hour by hour and between workdays and weekends, depending on furnace and production-line loads | Unexpected demand peaks raise the bill; saving or solar decisions are taken without being tested first |
| Environment | Grid electricity and burned fuel emit CO2 | The plant cannot link its energy plans to their carbon effect |
| Export and CBAM | The EU Carbon Border Adjustment Mechanism has been in its definitive phase since 1 January 2026. When verified emissions data are missing, default values with a mark-up are applied | Higher cost per tonne, and no early estimate to price a contract |

What a wrong forecast costs: if the forecast is too low, the plant is surprised by demand peaks and pays a higher bill; if it is too high, production or saving plans are made for consumption that never happens. For this reason the forecast is reported with its error in kWh (MAE), so managers can see how far to trust it. The cost effects are potential, not measured results.
## 3. The solution

The plant moves from **reacting** (waiting for the bill or a carbon charge) to
**planning ahead** (knowing what will happen and deciding on that basis).

**Before production (planning and contracting)**

1. The plant provides the last 24 hours of readings (96 readings, one every 15 minutes).
2. A neural network forecasts the next 24 hours (96 readings) and highlights peak hours.
3. Management tests scenarios before spending money: an energy-saving percentage, a solar share, or both.
4. A preliminary export-cost estimate supports pricing of the shipment.

**After production (actual shipment)**

1. The plant enters the actual readings.
2. The system compares them with the estimate and helps prepare the file for the accredited verifier.

The system is a decision-support tool, **not** a legal certificate.

## 4. Scope of this course project

| Module | Status in this project |
|---|---|
| Electricity forecasting (SimpleRNN, LSTM, GRU vs baselines) | **Implemented (core of the course)** |
| Saving simulator | Implemented: time-of-use load-shifting scenarios with energy and peak constraints |
| Carbon analysis (CO2 intensity from the dataset's CO2 column) | Implemented: same-timestamp unique training-input ratio |
| Renewable-energy simulator | Implemented: illustrative PV what-if |
| Carbon valuation calculator and downloadable reports | Implemented as an illustrative electricity-only scenario, not a CBAM obligation |

Note: tariff and carbon-price assumptions are illustrative and not independently verified; the dashboard is not a compliance calculator.

## 5. Task definition

| Item | Definition |
|---|---|
| Task | Multi-step time-series forecasting (regression) |
| Input | `(96, F)`: last 24 h of features at 15-minute resolution (`F` = 11 features, see section 7) |
| Output | `(96,)`: next 24 h of `Usage_kWh` |
| Loss | MSE |
| **Primary metric** | **MAE in kWh (original units)** |
| Secondary metrics | RMSE, R2 |
| Split | Chronological 70 / 15 / 15, never shuffled |
| Random seed | 42 |

All values are set in one place: [`configs/config.yaml`](configs/config.yaml).

**Why MAE:** it is expressed directly in kWh, so the energy engineer reads it as
the average error in real units, and it is less dominated by rare spikes than
RMSE. RMSE is reported to expose large peak errors.

## 6. Dataset

- **Steel Industry Energy Consumption**, UCI Machine Learning Repository (id 851)
- 35,040 rows, 15-minute readings (one full year), one small steel plant (DAEWOO Steel, South Korea)
- Licence: CC BY 4.0
- Citation: V E, S., Shin, C., & Cho, Y. (2021). *Steel Industry Energy Consumption* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52G8C
- Dataset page: https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption
Main columns used:

| Column | Meaning |
|---|---|
| `date` | Timestamp of the reading (day/month/year hour:minute) |
| `Usage_kWh` | Electricity used in the 15-minute interval (**the target**) |
| `Lagging_Current_Reactive.Power_kVarh`, `Leading_Current_Reactive_Power_kVarh` | Reactive power |
| `Lagging_Current_Power_Factor`, `Leading_Current_Power_Factor` | Power factor |
| `CO2(tCO2)` | CO2 emitted in the interval |

**Why this dataset meets the course criteria**

| Criterion | How the dataset meets it |
|---|---|
| Size | Sequence data with 35,040 time steps (minimum is 10,000) |
| Task difficulty | Forecasting with a non-trivial baseline to beat: "tomorrow = today" (see Results) |
| Real-world mess | Mixed feature types (numeric plus text columns such as `WeekStatus`, `Day_of_week`, `Load_Type`); duplicates and missing values are checked in the EDA |
| Not a toy | Real industrial smart-meter data, not a tutorial dataset |
| Licence | CC BY 4.0, cited above |
| Feasibility | Baselines run in seconds; neural models are designed to train in under 30 minutes on a free Colab GPU |

The raw data are **not stored in git**. Download them with:

```bash
python data/download_data.py
```

## 7. Method: how the project works

1. **Load and validate** (`src/data.py`): parse dates, sort by time, and reject duplicate timestamps or non-15-minute gaps.
2. **Features:** 6 historical numeric channels (`Usage_kWh` plus five electrical/CO2 measurements) and 5 deterministic time features (`hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend`), so the final model input has `F = 11`. `Load_Type` is excluded because it is derived from load and is not known for future timestamps.
3. **Chronological split:** first 70% of the year for training, next 15% for validation, last 15% for test. Nothing is shuffled, so the model is never tested on data from before its training period.
4. **Scaling:** numeric scalers are fitted on the **training split only** and then applied to validation and test. The historical `Usage_kWh` input channel and target share the same target scaler.
5. **Windowing:** each sample is 96 past steps (input) and the next 96 values of `Usage_kWh` (target). Training windows slide by 1 step; validation and test target blocks do not overlap (adjacent complete input-target pairs can overlap).
6. **Baselines** (`src/models.py`): simple models every neural network must beat:
   - *Seasonal naive*: tomorrow = today (repeat the last 24 h).
   - *Last value*: repeat the last reading for the next 24 h.
   - *Ridge regression*: a linear model on the flattened input window.
7. **Neural models** (SimpleRNN, LSTM, GRU, built in Keras): trained with MSE loss and compared with the baselines on MAE in kWh.
8. **Logging:** every run is appended to `experiments/experiment_log_reproduced.csv` (baselines), `experiments/phase3_experiment_log.csv` (Phase 3), and `experiments/phase4_experiment_log.csv` (Phase 4 tuning/ablations/final seeds).

## 8. Repository structure

```
greentrade-ai/
├── README.md              this file
├── requirements.txt       package requirements
├── configs/
│   └── config.yaml        all experiment settings (seed, split, window sizes)
├── data/
│   └── download_data.py   downloads the dataset (no raw data in git)
├── docs/                  model design and metrics notes
├── notebooks/             01_eda.ipynb, 02_preprocessing.ipynb, 02_results.ipynb
├── src/
│   ├── data.py            loading, cleaning, splitting, scaling, windowing
│   ├── models.py          baselines and neural architectures
│   ├── train_neural.py    recurrent training loop and callbacks
│   ├── run_experiments.py tuning, ablations and 3-seed final runs
│   ├── evaluate.py        metrics in kWh, plots, error analysis
│   ├── predict.py         inference on raw input
│   └── run_baselines.py   evaluates the baselines and logs them
├── experiments/           experiment log (CSV) and saved curves
├── models/                final saved model and preprocessing objects
├── app/                   demo application
└── report/                report PDF, slides, figures
```

## 9. Setup and run

```bash
git clone https://github.com/wafaaalkaddaf-afk/greentrade-ai.git
cd greentrade-ai
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python data/download_data.py
python run_preprocessing.py --csv data/raw/Steel_industry_data.csv --output outputs
python -m src.run_baselines --author "YOUR NAME"
python -m pytest -q
```

Use Python 3.10-3.12 for TensorFlow compatibility. On Windows, replace
`python` with `py` if `python` is not available.

`run_baselines` prints the validation MAE, RMSE and R2 of the three baselines
(expected: 15.455 / 31.056 / 12.580 MAE) and writes
`experiments/baseline_results_reproduced.csv` and `experiments/experiment_log_reproduced.csv`.
Run all commands from the repository root.

To explore the data, open `notebooks/01_eda.ipynb` in Jupyter or VS Code.

Train recurrent models with:

```bash
python -m src.train_neural --model all
python -m src.run_experiments --author "YOUR NAME" --stage tune
python -m src.run_experiments --author "YOUR NAME" --stage select
python -m src.run_experiments --author "YOUR NAME" --stage final
```

`src.train_neural` saves each completed model, metrics, training history, and
learning curve under `outputs/neural/`. It reuses completed runs with matching
settings on later invocations. After an intentional retraining, use `python scripts/sync_phase3_artifacts.py --author "YOUR NAME" --date YYYY-MM-DD` to append changed artifact results without discarding historical runs. Add `--force` to train again, for example:

```bash
python -m src.train_neural --model all --force
```

Evaluate the frozen models on the held-out test set using the packaged arrays (no raw CSV required for this step):

```bash
python -m src.evaluate
```

Run a raw-CSV 96-row forecast or start the live demo:

```bash
python -m src.predict --csv data/demo_window.csv --json
python -m streamlit run app/dashboard.py
```

The full dashboard has Overview, Energy Forecast, Energy Saving Simulator, Carbon Analysis, Reports, Renewable Energy, CBAM Calculator, and General Forecast screens. Its business scenarios always use the bundled representative test window; uploaded data is forecast separately.

- **Public browser-only forecast demo:** [GreenTrade AI](https://greentrade-ai-forecast.dependableraspberry64.chatgpt.site). No installation is needed. It offers a cross-site general neural model and the original three-seed LSTM in JavaScript. The public demo is the compact forecasting app, **not** the eight-screen Streamlit dashboard.
- **Compact Python forecast app (general or specialized):** `python -m streamlit run app/app.py`
- **Browser demo offline source:** `python -m http.server 8000 --directory web_demo`, then open `http://localhost:8000`.
- **Dashboard documentation and validation:** [docs/dashboard.md](docs/dashboard.md).

The included demo CSV reconstructs the first saved training input window (not the original raw CSV); it contains 96 conventional timestamps and all required numeric measurements. Upload it in Streamlit or use the command above. For other CSVs, use `--timestamps auto|uci|normal` if needed. The default model is the three-seed ensemble; `--model path/to/file.keras` explicitly requests a single model.

The held-out test report, final model files, worst-window analysis, technical
report, and slides are included:

- `experiments/test_results.json`
- `experiments/test_worst_20.csv`
- `experiments/deployment_metrics.json`
- `models/final_seed42.keras`, `models/final_seed43.keras`, `models/final_seed44.keras`
- `report/technical_report.pdf`
- `report/slides.pptx`

## 10. Results

Validation results of the baselines (the test set is used once, at the end).
Reproduced values are saved in `experiments/baseline_results_reproduced.csv`.

| Model | Reproduced Val MAE (kWh) | Reproduced Val RMSE (kWh) | Reproduced Val R2 |
|---|---:|---:|---:|
| Seasonal naive (tomorrow = today) | 15.4546 | 29.0386 | 0.1070 |
| Last value | 31.0561 | 41.6237 | -0.8347 |
| Ridge regression | 12.5798 | 18.8115 | 0.6253 |

These values were re-run from the uploaded CSV using the corrected pipeline in this package, with 11 features and 53 non-overlapping validation windows. Ridge regression (alpha = 1.0, trained on all 24,337 training windows; timestamps corrected for the UCI midnight-row quirk, see Limitations) is the strongest baseline in this run; subsequent neural models must be compared using the same feature set, split, stride and metrics.

Final held-out test results:

| Model | Test MAE (kWh) | Test RMSE (kWh) | Test R2 |
|---|---:|---:|---:|
| Seasonal naive | 14.8054 | 27.1763 | 0.2502 |
| Last value | 21.3817 | 37.6538 | -0.4393 |
| Ridge regression | 14.2311 | 19.7852 | 0.6026 |
| Final LSTM seed 42 | 11.8520 | 18.8830 | 0.6380 |
| Final LSTM seed 43 | 11.1618 | 17.8015 | 0.6783 |
| Final LSTM seed 44 | 11.2102 | 18.1814 | 0.6644 |
| Three-seed mean ± std | 11.4080 ± 0.3853 | 18.2886 ± 0.5487 | 0.6602 ± 0.0205 |
| Final LSTM ensemble | **11.2207** | **18.1097** | **0.6671** |

The unclipped ensemble improves test MAE by 21.15% over Ridge and 24.21% over seasonal naive. The app and CLI now serve this three-seed ensemble; negative forecasts are floored at zero. On the frozen held-out predictions, 3/5,088 values were floored (MAE 11.2200, RMSE 18.1096, R² 0.6671). This serving rule is reported separately, with raw research metrics preserved. The historical combined LSTM configuration (128 units, lr=0.003) was frozen before evaluation; the best individual validation trial was 128 units, lr=0.001 (MAE 9.2886 vs combined 9.8975). No model was reselected after inspecting test results.
Full machine-readable metrics are in `experiments/test_results.json`; the 20 worst
windows are listed in `experiments/test_worst_20.csv`.

## 11. Project status

| Item | Owner | Status |
|---|---|---|
| Repository skeleton | Tech Lead | Done |
| Problem statement and config | Tech Lead | Done |
| Data pipeline (leak-free split, scaling, windows) | Data Engineer / Tech Lead | Done |
| EDA with findings table | Tech Lead | Done |
| Baselines | Tech Lead | Done |
| Models A, B, C with hand parameter counts | Model Architect | Done |
| Tuning and ablations | Experimentation Engineer | Done |
| Held-out test evaluation and 20-window analysis | Evaluation Engineer | Done |
| Saved final models and preprocessing objects | Evaluation Engineer | Done |

## 12. Team contributions

| Member | GitHub | Work package | Main files | Experiments run |
|---|---|---|---|---|
| Wafaa | wafaaalkaddaf-afk | Tech Lead, EDA, baselines | README, configs, notebooks/01_eda.ipynb, src/data.py, src/models.py (baselines), src/evaluate.py (metrics) | B001-B003 |
| Mariam | Maryam7075m | Data Engineer | src/data.py | imbalance/augmentation ablations |
| Donia | dodoali202005-netizen | Model Architect | src/models.py (Models B, C) | architecture and regularization ablations |
| Menna Allah Ahmed| mn26-s | Experimentation Engineer | src/run_experiments.py, src/train_neural.py, experiments/ | learning-rate, batch-size, optimizer studies |
| Rodina Hassan | RodinaHassan | Evaluation and Deployment | src/evaluate.py, src/predict.py, app/, report/ | held-out test evaluation, 20-window error analysis, latency benchmark |

## 13. Limitations and ethics

- One year of data from one plant: the test period (last ~15%) may differ from training (distribution shift), and results may not transfer to other plants.
- The data are public and contain no personal information.
- Benefits described for factory owners (lower bills, better pricing) are **potential benefits**, not measured results.
- The system is a course project and decision-support concept, not a certified emissions-verification tool.

## 14. AI tools statement

AI coding assistance was used as an engineering aid to inspect the repository,
refactor inference and report-generation scripts, add regression tests, and
format documentation. Historical training results were supplied by the team. The corrected release includes an AI-assisted independent saved-weight audit and code/documentation changes; the full TensorFlow training and live Streamlit test should still be run in the team environment.

## 15. References

1. V E, S., Shin, C., & Cho, Y. (2021). Steel Industry Energy Consumption. UCI ML Repository. https://doi.org/10.24432/C52G8C
2. Sathishkumar V E, Shin C., Cho Y. (2021). Efficient energy consumption prediction model for a data analytic-enabled industry building in a smart city. *Building Research & Information*, 49(1), 127-143.
3. European Commission, Carbon Border Adjustment Mechanism: https://taxation-customs.ec.europa.eu/carbon-border-adjustment-mechanism_en

## Release validation

See `REVIEW_AND_FIXES.md` for the audit, preserved historical results, and verification limits.

## Final discussion release (rubric-aligned)

**Report:** `report/technical_report.pdf` (10 content pages + references), editable DOCX alongside it. Use `report/slides.pptx` and `report/DISCUSSION_GUIDE.md` for the 10-minute pitch. See `docs/SUBMISSION_CHECKLIST.md` for rubric evidence and account-specific remaining items.

### Fast reproducibility command — no training

From a fresh extracted copy or a fresh clone of the **reviewed final commit**, with Python 3.12:

```bash
python -m pip install -r requirements-ci.txt
python -m scripts.verify_generalization
python -m scripts.verify_dashboard
node scripts/verify_browser_engine.mjs
python -m unittest discover -s tests -p test_generalization.py -v
python -m unittest discover -s tests -p test_dashboard_core.py -v
```

This independently reproduces the 90 frozen generalization result rows and the steel ensemble test forecast with exported weights. Full TensorFlow reproduction is `python -m src.evaluate` after installing `requirements.txt`; no neural-model retraining is needed. GitHub Actions is configured in `.github/workflows/ci.yml`; confirm actual hosted runs after push. The lightweight review ran on already available dependencies (see verification report); clean dependency installation and the TensorFlow/Streamlit tests still need a fresh user/CI environment.

### Live demo (held-out inputs)

```bash
python -m http.server 8000 --directory web_demo
```

Open http://localhost:8000 and upload `data/heldout_demo/unseen_input.csv` (UN_9, first test window). Column names: timestamp, energy_kWh; unit kWh; interval-end timestamps. Click Generate forecast, then export the results. The expected forecast total is 1294.29 kWh; measured future total is 1165.33. The model's window MAE is 1.97 vs 1.62 kWh for yesterday; this first window is not cherry-picked to favor the model. Upload `failure_input.csv` (UN_3, window 32) for a large failure (model MAE 8.79 vs 1.02 for yesterday); compare using the corresponding actual CSV. Never upload the future actual CSV as model input. Run the real CLI cases with `python -m scripts.demo_heldout --case unseen` and `python -m scripts.demo_heldout --case failure`. The browser prediction engine was independently checked against the Python outputs for both cases. The Python app also supports a validation-residual diagnostic band and seed dispersion; neither is a calibrated confidence interval. Both sites were entirely excluded from training and validation. The historical `data/demo_window.csv` is a training example and must not be presented as an unseen input.

### Optimization and experiment inventory

The shared predictor caches immutable weights by file path, modification time and size. This eliminates repeated compressed NPZ reads; changed artifacts invalidate the cache. `python -m scripts.verify_generalization --benchmark` reproduces timing measurements (machine-dependent). On the local Linux review run, median single-window inference fell from 1.034 to 0.299 ms (3.46×), with exactly equal forecasts. The 74,194-byte NPZ is unchanged. This benchmark excludes CSV parsing and UI and is not the LSTM ensemble latency.

`experiments/experiment_inventory.csv` indexes historical and shared-model comparisons without modifying their original logs. Missing historical metrics/dates/times are explicitly left blank.

### Final submission (repository owner)

Do not overwrite teammates' contribution history. Put these changes on a new branch, review and merge via pull request, check CI and use the existing remote repository. After the full check, tag the actual reviewed final commit and push the tag:

```bash
git tag v1.0
git push origin v1.0
```

Only run the tag commands after merging and confirming with the team. Record and upload the demo video to Canvas using your university account if required; a video is deliberately not included in this release.
