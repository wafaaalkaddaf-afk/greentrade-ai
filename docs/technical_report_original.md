# GreenTrade AI: 24-Hour Steel-Plant Electricity Forecasting

**AIE231 Neural Networks Course Project**

## 1. Abstract

GreenTrade AI is a 24-hour electricity-forecasting decision-support system for
industrial steel operations. It predicts 96 consecutive 15-minute usage values
from the preceding 96 observations. The project compares naive and ridge
baselines with SimpleRNN, LSTM, and GRU models, performs controlled tuning and
ablation studies, and evaluates final LSTM seeds on a held-out test set. The
three-seed ensemble achieved 11.2207 kWh test MAE, 18.1097 kWh test RMSE, and
0.6671 R².

## 2. Introduction and Problem Statement

Plant operators need an estimate of the next day's electricity consumption to
plan production and avoid demand peaks. Under-forecasting can cause surprise
peak charges and operational disruption. Over-forecasting can produce unnecessary
or poorly timed production changes. MAE is the primary metric because it measures
average error in kWh, while RMSE identifies large peak errors.

## 3. Dataset and Exploratory Analysis

The public UCI Steel Industry Energy Consumption dataset contains 35,040
15-minute observations over one year. The raw file has 11 columns and no missing
or duplicated rows after validation. Midnight readings stamped NSM=0 are shifted
by one day to match the timestamp with the 15-minute chronology. IQR analysis
identified 328 statistical outliers, representing 0.936% of rows; they were
retained because plant peaks may be operational rather than errors.

## 4. Methodology

Each input is `(96, 11)` and contains six historical numeric channels plus five
cyclic or binary calendar channels. The target is `(96,)`. Chronological 70/15/15
splits are used. StandardScaler is fitted only on training rows. Windows are
created within each split, with stride 1 for training and stride 96 for
validation and test.

The baselines are tomorrow=today, last-value repetition, and ridge regression.
The neural architectures are SimpleRNN, LSTM, and GRU with 64 recurrent units,
20% dropout, a linear 96-unit output, MSE loss, and early stopping.

## 5. Neural Architectures and Parameter Counts

The hand-computed parameter counts are:

| Model | Recurrent parameters | Dense parameters | Total |
|---|---:|---:|---:|
| SimpleRNN | 4,864 | 6,240 | 11,104 |
| LSTM | 19,456 | 6,240 | 25,696 |
| GRU | 14,784 | 6,240 | 21,024 |

The counts match `model.summary()`. The five saved Phase 3 model artifacts have validation MAE 10.3814 (LSTM Adam), 12.0013 (SimpleRNN Adam), 11.3122 (GRU Adam), 15.0800 (LSTM SGD momentum), and 21.1027 (LSTM SGD). The original logs P3-001 to P3-005 are preserved; P3-006 to P3-008 reconcile the saved Adam artifacts. LSTM gates limit vanishing-gradient loss,
while Adam clipnorm=1.0 limits exploding-gradient risk.

## 6. Experiments

Phase 4 controlled tuning uses a fixed LSTM reference: 64 units, 0.2 dropout,
tanh, learning rate 0.001, batch size 64, Adam, and no shuffling. Three learning
rates, batch sizes, optimizers, and unit counts were tested. Ablations covered
dropout, activation, recurrent type, calendar features, shuffling, and Gaussian noise. Noise 0.02 / 0.05 produced MAE 10.4902 / 10.3523 kWh, versus 10.3120 for the reference.

The independently selected configuration was 128 units and learning rate 0.003;
it was checked on validation (9.8975 kWh) and frozen before the held-out evaluation with seeds 42, 43, and 44. The 128-unit trial at learning rate 0.001 actually achieved the best individual validation MAE (9.2886 kWh). We retain the historically frozen combined configuration rather than reselect after observing the test results.

## 7. Results and Error Analysis

The final validation mean was 10.1529 ± 0.3098 kWh MAE. The held-out test results
are recorded in `experiments/test_results.json`.

| Model | Test MAE | Test RMSE | Test R2 |
|---|---:|---:|---:|
| Seasonal naive | 14.8054 | 27.1763 | 0.2502 |
| Last value | 21.3817 | 37.6538 | -0.4393 |
| Ridge regression | 14.2311 | 19.7852 | 0.6026 |
| LSTM seed 42 | 11.8520 | 18.8830 | 0.6380 |
| LSTM seed 43 | 11.1618 | 17.8015 | 0.6783 |
| LSTM seed 44 | 11.2102 | 18.1814 | 0.6644 |
| LSTM ensemble | 11.2207 | 18.1097 | 0.6671 |

The 20 largest ensemble errors are saved in `experiments/test_worst_20.csv`.

### Learning-Curve Interpretation

The reference LSTM, 128-unit tuning run, and final seeds converge smoothly; validation
loss is generally below training loss because dropout is active during training only.
The reference curve starts with a larger training loss and gradually approaches the
stable validation loss. The 128-unit run is slightly lower in validation loss and
was selected for the combined configuration.

The original ReLU ablation had an unstable first epoch at `5.6e18` MSE. A reproducibility
rerun with seed 42 reproduced the instability, and a corrected initialization rerun
removed the `1e18`-scale spike but retained a first-epoch loss of 205.94. It also
converged to a worse validation MAE of 11.4043 kWh than the tanh reference. ReLU is
therefore not selected and its instability is reported honestly rather than hidden.

SGD and SGD with momentum show substantially slower convergence than Adam, and neither
matches Adam under the same 50-epoch schedule. Where validation loss rises after its minimum, early stopping restores the best weights. This does not establish that all final runs overfit.
Most failures are peak underpredictions: the model frequently predicts peaks near
65–70 kWh while actual peaks exceed 110 kWh. The second recurring category is
rapid transition or low-load overprediction. A concrete proposed fix is to add
multi-scale seasonal context, such as a 672-step weekly channel or peak-demand
features, and oversample peak-transition training windows.

## 8. Deployment

`src/predict.py` takes raw CSV rows, applies the same feature engineering and
training-fitted scalers, loads all three frozen seed models, averages their forecasts, inverse-scales, and floors negative kWh at zero. The held-out evaluation of the frozen serving rule clipped 3 of 5,088 values; MAE 11.2200 kWh, RMSE 18.1096 kWh, R² 0.6671. The original unclipped research results remain unchanged. Historical latency did not record the model count and is not a measured ensemble latency.
The Streamlit application accepts at least 96 rows and exposes a failure example.
Final seed models are in `models/`; saved scaler parameters are in `outputs/`. Use `data/demo_window.csv` for a quick demonstration without downloading the raw dataset. This file reconstructs the first stored training window from saved scaler parameters.

## 9. Limitations and Ethics

The dataset covers one plant for one year, so generalization to other plants or
years is unverified. The result is a course decision-support model, not a certified
meter forecast or emissions-verification tool. Public sensor data contain no
private personal identifiers. Extreme peaks may reflect production operations
and must be interpreted by plant staff.

## 10. Team Contributions

| Member | Work package | Main files |
|---|---|---|
| Wafaa | Tech Lead, EDA, baselines | README, data.py, models.py, evaluate.py |
| Mariam | Data engineering | data.py, preprocessing pipeline |
| Donia | Model architecture | models.py, architecture and regularization experiments |
| Menna Allah Ahmed | Experimentation | run_experiments.py, tuning and ablations |
| Rodina | Evaluation and deployment | evaluate.py, predict.py, app |

## References

1. V. E. Sathishkumar, C. Shin, Y. Cho, "Efficient energy consumption prediction
model for a data analytic-enabled industry building in a smart city," 2021.
2. UCI Machine Learning Repository, Steel Industry Energy Consumption, DOI
10.24432/C52G8C.
