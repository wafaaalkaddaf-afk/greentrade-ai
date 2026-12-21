#  Experimentation Report

## 1. Role and Responsibilities
Member 5 (Experimentation Engineer) is responsible for systematic hyperparameter tuning, ablation studies, experiment tracking, reproducibility, and learning-curve interpretation.

## 2. Experiment Setup
- Dataset: UCI Steel Industry Energy Consumption.
- Forecasting task: 96 previous readings to predict the next 96 readings.
- Random seed: 42.
- Data split: chronological 70% training, 15% validation, 15% testing.
- Scaling: StandardScaler fitted on training data only.
- Current evaluation stride: 96 for validation and test.
- Primary metric: MAE.
- Secondary metrics: RMSE and R2.

## 3. Baseline Results

| Model | MAE (kWh) | RMSE (kWh) | R2 |
|---|---:|---:|---:|
| Seasonal Naive | 15.4546 | 29.0386 | 0.1070 |
| Last Value | 31.0561 | 41.6237 | -0.8347 |
| Ridge Regression | 12.5798 | 18.8115 | 0.6253 |

These values match `baseline_results_reproduced.csv` and
`experiment_log_reproduced.csv` (validation, 53 windows).

## 4. Initial Findings
Ridge Regression achieved the lowest MAE and RMSE and the highest R2
among the three baseline models. It is therefore the strongest baseline
in the currently available results.

The Last Value baseline performed worst, with a negative R2.

## 5. Reproducibility and Logging
- Experiment records are stored in experiment_log_reproduced.csv and the Phase 3/4 logs.
- Unified baseline results are stored in baseline_results_reproduced.csv.
- Evaluation metric definitions are documented in metrics_guide.md.
- Shared experiment settings are documented in fixed_settings.md.
- The random seed is fixed at 42.

## 6. Shared Protocol
The project design and `fixed_settings.md` agree on 11 input features,
chronological 70/15/15 splits, training stride 1, and validation/test
stride 96 (53 non-overlapping windows per evaluation split). The older
12-feature / stride-1 note is not the active protocol. All comparisons
must follow the fixed settings unless the team formally changes them.

## 7. Phase 4: Tuning and Ablations
The Phase 4 plan is in `configs/phase4.yaml`, and its runner is
`src/run_experiments.py`. It contains 17 reference/tuning/ablation runs:
one reference, eight one-factor tuning alternatives, and eight ablation
variants across six ablation questions. The combined best settings are
then trained once as `selected_validation` before the three final seeds
(42, 43, 44). This extra validation run checks that the independently
selected factor values work together.

The runner loads only training and validation arrays during tuning and
selection. The training runner now never loads the held-out test arrays; src.evaluate evaluates the frozen models separately. Selection is based on validation MAE.
The final three-seed results should be reported as mean ± standard
deviation.

Run from the repository root:

```bash
python -m src.run_experiments --author "YOUR NAME" --stage tune
python -m src.run_experiments --author "YOUR NAME" --stage select
python -m src.run_experiments --author "YOUR NAME" --stage final
```

## 8. Deliverable Status

- [x] Phase 1 shared protocol documented.
- [x] Baseline and Phase 3 experiment logs available.
- [x] Phase 4 configuration and runner integrated.
- [x] Phase 4 plan tests passed (3 tests).
- [x] Completed 15 Phase 4 tuning and ablation experiments.
- [x] Selected the final configuration using validation MAE.
- [x] Completed combined configuration validation.
- [x] Completed three final-seed experiments (42, 43, 44).
- [x] Generated Phase 4 results tables and learning curves.
- [x] Calculated mean and standard deviation across final seeds.
- [x] Complete final test-set evaluation with `python -m src.evaluate`.
- [x] Complete 20-window worst-case error analysis.

### Phase 4 Final Results

Selected configuration:
- Model: LSTM
- Units: 128
- Dropout: 0.2
- Activation: tanh
- Learning rate: 0.003
- Batch size: 64
- Optimizer: Adam
- Calendar features: Enabled
- Shuffle: False

Final validation results across three random seeds:

| Metric | Mean ± Std |
|---|---:|
| MAE (kWh) | 10.1529 ± 0.3098 |
| RMSE (kWh) | 17.1320 ± 0.1254 |
| R² | 0.6892 ± 0.0045 |

The final configuration was evaluated using three random seeds (42, 43, and 44). The validation results above were used strictly for model selection; final held-out test evaluation and 20-window worst-case error analysis are complete and recorded in `experiments/test_results.json` and `experiments/test_worst_20.csv`.


**Selection qualification:** the historically frozen combined configuration achieved validation MAE 9.8975; the best single tuning trial achieved 9.2886 using 128 units and lr=0.001. Existing final models remain frozen; a fresh experiment chooses the best observed validation candidate. The Gaussian noise ablations at 0.02 and 0.05 yielded MAE 10.4902 / 10.3523, neither improved on the reference 10.3120.
