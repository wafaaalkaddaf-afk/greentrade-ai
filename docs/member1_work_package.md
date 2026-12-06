# Member 1 — Tech Lead, EDA and Baselines

## Your responsibility
You own the project definition and coordination, EDA evidence, baseline benchmark, and the integration/README/config consistency. You do not own the neural-network training or final deployment work assigned to other members.

## Required deliverables you own
1. `README.md`: project purpose, dataset citation, forecasting task, setup, and team roles.
2. `configs/config.yaml`: one agreed configuration used by all members.
3. `docs/model design.md`: agreed task definition, feature list, input/output shapes, leakage rules and model comparison protocol.
4. `notebooks/01_eda.ipynb`: actual data exploration and written findings.
5. `src/data.py`: shared data-loading, feature engineering, scaling and sequence preparation contract. Coordinate changes with Member 2.
6. `src/models.py`: baseline implementations (coordinate with neural-model owner so architectures are added without overwriting baselines).
7. `src/evaluate.py`: shared metric definitions in original kWh.
8. `src/run_baselines.py`: reproducible baseline runner.
9. `experiments/baseline_results_reproduced.csv` and `experiments/experiment_log_reproduced.csv`: outputs from a real run on the team's CSV.
10. Update `experiments/fixed_settings.md` so every member uses the same protocol.

## Dataset facts verified from the uploaded CSV
- 35,040 rows; 11 raw columns.
- All 11 columns listed in the dataset report.
- 0 missing values in every column.
- 0 duplicate rows and 0 duplicate timestamps.
- 35,039 intervals, all exactly 15 minutes.
- Timestamp range: 2018-01-01 00:15 through 2019-01-01 00:00 (after shifting the 365 midnight rows, NSM = 0, by +1 day; the raw file stamps them with the previous date).
- `Usage_kWh` target: mean 27.3869, median 4.57, min 0, max 157.18.
- IQR rule flags 328 readings (0.936%) as statistical outliers; do not automatically delete them.
- Autocorrelation: lag 96 = 0.6063; lag 672 = 0.6767.

## Agreed forecasting protocol
- Input: previous 96 rows, output: next 96 `Usage_kWh` values.
- 6 historical numeric features: `Usage_kWh`, both reactive power columns, `CO2(tCO2)`, both power-factor columns.
- 5 time features: hour sine/cosine, weekday sine/cosine, weekend flag.
- F = 11; input shape `(batch, 96, 11)`; output shape `(batch, 96)`.
- `Load_Type` excluded because it is derived from load and not known for future steps.
- No future measured features are supplied to the model.
- Chronological 70/15/15 split, no shuffle; create windows inside each split.
- Fit scalers on training rows only.
- Train stride 1; validation/test stride 96.
- Primary metric MAE in kWh; secondary RMSE and R².

## Reproduced validation baselines
Run:
`python -m src.run_baselines --author "Your Name"`

Expected outputs from the uploaded CSV and corrected pipeline:
- Seasonal Naive: MAE 15.4546, RMSE 29.0386, R² 0.1070.
- Last Value: MAE 31.0561, RMSE 41.6237, R² -0.8347.
- Ridge Regression: MAE 12.5798, RMSE 18.8115, R² 0.6253.

These results use 53 non-overlapping validation windows and are not test results. Do not mix them with the older recovered historical numbers in `baseline_results.csv`.

## Exact GitHub files to commit for your work
Commit the files you changed/own:
- `README.md`
- `configs/config.yaml` (only if changed)
- `docs/model design.md`
- `experiments/fixed_settings.md`
- `notebooks/01_eda.ipynb`
- `notebooks/02_preprocessing.ipynb` (updated shared preprocessing walkthrough)
- `src/data.py`
- `src/run_baselines.py`
- `experiments/baseline_results_reproduced.csv`
- `experiments/experiment_log_reproduced.csv`
- `docs/member1_work_package.md`

Coordinate edits to `src/models.py` and `src/evaluate.py` with the relevant team members rather than overwriting their changes.

## Before pushing
- Run `python -m src.run_baselines --author "Your Name"` from the repo root.
- Check that `experiments/baseline_results_reproduced.csv` is updated.
- Run both notebooks top-to-bottom.
- Ensure raw data under `data/raw/` is not committed (it is ignored by `.gitignore`).
- Commit under your own GitHub account and describe exactly what you changed.
