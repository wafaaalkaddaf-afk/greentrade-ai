# Fixed Experiment Settings — Agreed Phase 1 Protocol

## Dataset
- UCI Steel Industry Energy Consumption, 35,040 rows and 11 raw CSV columns.
- Date range: 2018-01-01 00:15 to 2019-01-01 00:00 (after the midnight-row fix below).
- Timestamp fix: the raw CSV stamps each 00:00 reading (NSM = 0) with the date of the day that is ending, so those 365 rows are shifted by +1 day in `load_and_validate`; verified against NSM in 100% of rows.
- Sampling interval verified: every 15 minutes, with no timestamp gaps or duplicates.
- Target: `Usage_kWh`.

## Forecast task
- Input: previous 96 observations (24 hours).
- Output: next 96 `Usage_kWh` values (24 hours).
- Final feature count: F = 11.
- Input shape: `(samples, 96, 11)`.
- Output shape: `(samples, 96)`.

## Final model input features
Six historical measured numeric channels:
1. `Usage_kWh` (past values only)
2. `Lagging_Current_Reactive.Power_kVarh` (past values only)
3. `Leading_Current_Reactive_Power_kVarh` (past values only)
4. `CO2(tCO2)` (past values only; unit/meaning requires caution)
5. `Lagging_Current_Power_Factor` (past values only)
6. `Leading_Current_Power_Factor` (past values only)

Five deterministic time features:
7. `hour_sin`
8. `hour_cos`
9. `dow_sin`
10. `dow_cos`
11. `is_weekend`

`date`, `NSM`, `WeekStatus`, `Day_of_week`, and `Load_Type` are not passed as raw model features. `Load_Type` is excluded because it is a load category related to the target and is not known for future forecast steps.

## Splits, scaling and windows
- Chronological split: 70% train / 15% validation / 15% test.
- No shuffle.
- Split rows first; create windows separately inside each split.
- Fit numeric scalers using training rows only.
- Historical `Usage_kWh` input channel and target use the same target scaler.
- Training window stride: 1.
- Validation/test stride: 96 (non-overlapping daily evaluation windows).
- Seed: 42.

Expected shapes for the supplied CSV:
- Train: X `(24337, 96, 11)`, y `(24337, 96)`.
- Validation: X `(53, 96, 11)`, y `(53, 96)`.
- Test: X `(53, 96, 11)`, y `(53, 96)`.

## Evaluation
- Primary metric: MAE in original kWh.
- Secondary metrics: RMSE in original kWh and R².
- Model selection on validation only.
- Test set reserved for final evaluation.

## Baselines
1. Seasonal Naive: repeat the previous 96 target readings as the next 96.
2. Last Value: repeat the last observed target value for all 96 future steps.
3. Ridge Regression: flattened `(96, 11)` input to 96 outputs.

All models must use the same features, splits, evaluation stride and metrics. If any setting changes, rerun every baseline and neural model.
