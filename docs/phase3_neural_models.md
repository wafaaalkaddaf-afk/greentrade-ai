
# GreenTrade AI — Phase 3: Neural Network Development

## 1. Objective

The objective of Phase 3 is to implement, train, and
evaluate three recurrent neural network architectures
for electricity consumption forecasting:

- SimpleRNN
- LSTM
- GRU

The models predict electricity consumption for the
next 24 hours using the previous 24 hours of
historical measurements and calendar features.

## 2. Input and Output Specification

- Sampling interval: 15 minutes
- Input window: 96 time steps (24 hours)
- Forecast horizon: 96 time steps (24 hours)
- Number of input features: 11
- Input shape: (batch_size, 96, 11)
- Output shape: (batch_size, 96)
- Forecasting strategy: Direct multi-step forecasting

### Input Features

Historical features:

1. Usage_kWh
2. Lagging_Current_Reactive.Power_kVarh
3. Leading_Current_Reactive_Power_kVarh
4. CO2(tCO2)
5. Lagging_Current_Power_Factor
6. Leading_Current_Power_Factor

Calendar features:

7. hour_sin
8. hour_cos
9. dow_sin
10. dow_cos
11. is_weekend

## 3. Data Preparation

The dataset was split chronologically into training,
validation, and test sets.

| Dataset | Percentage | Input Shape | Target Shape |
|---|---:|---|---|
| Training | 70% | (24337, 96, 11) | (24337, 96) |
| Validation | 15% | (53, 96, 11) | (53, 96) |
| Test | 15% | (53, 96, 11) | (53, 96) |

Standardization parameters were fitted using training
data only.

Window generation was performed separately for each
data split to prevent windows from crossing split
boundaries.

Training stride: 1
Evaluation stride: 96

The test set was reserved for subsequent evaluation
and was not used for Phase 3 model selection.

## 4. Model Architectures

### 4.1 SimpleRNN

```mermaid
flowchart TD
    A["Input: (None, 96, 11)"]
    B["SimpleRNN: 64 units, tanh"]
    C["Output: (None, 64)"]
    D["Dropout: 0.2"]
    E["Dense: 96 units, linear"]
    F["Forecast: (None, 96)"]
    A --> B --> C --> D --> E --> F
```

### 4.2 LSTM

```mermaid
flowchart TD
    A["Input: (None, 96, 11)"]
    B["LSTM: 64 units, tanh"]
    C["Output: (None, 64)"]
    D["Dropout: 0.2"]
    E["Dense: 96 units, linear"]
    F["Forecast: (None, 96)"]
    A --> B --> C --> D --> E --> F
```

### 4.3 GRU

```mermaid
flowchart TD
    A["Input: (None, 96, 11)"]
    B["GRU: 64 units, tanh"]
    C["Output: (None, 64)"]
    D["Dropout: 0.2"]
    E["Dense: 96 units, linear"]
    F["Forecast: (None, 96)"]
    A --> B --> C --> D --> E --> F
```

### 4.4 Layer Shapes

| Layer | Output Shape |
|---|---|
| Input | (None, 96, 11) |
| Recurrent Layer | (None, 64) |
| Dropout | (None, 64) |
| Dense | (None, 96) |

The recurrent layers use return_sequences=False,
producing a single final hidden representation.

## 5. Architecture Design Justification

### SimpleRNN

SimpleRNN provides a lightweight recurrent baseline
with the lowest parameter count. However, it may
struggle to capture long-term dependencies due to
vanishing gradients.

### LSTM

LSTM uses a cell state and gating mechanisms to
retain relevant historical information and mitigate
the vanishing gradient problem.

It is suitable for learning temporal dependencies
in electricity consumption sequences.

### GRU

GRU uses update and reset gates to control information
flow. Its simpler gating structure requires fewer
parameters than LSTM while retaining the ability to
learn temporal dependencies.

### Hidden Units

All architectures use 64 hidden units to provide
a consistent initial comparison.

This value is an initial design choice rather than
an experimentally optimized hyperparameter.

### Activation Functions

The tanh activation function provides nonlinear
recurrent representations.

A linear output activation is used because
electricity consumption forecasting is a continuous
regression task.

### Dropout

A dropout rate of 0.2 is applied after the recurrent
layer to reduce overfitting.

Dropout is active during training and disabled
during inference.

### Loss Function

Mean Squared Error (MSE) is used as the training
objective because the task is continuous regression.

MSE penalizes larger forecasting errors more heavily.

## 6. Manual Parameter Calculations

Let:

- d = 11 input features
- h = 64 hidden units
- o = 96 output values

### 6.1 SimpleRNN

Input weights:
11 x 64 = 704

Recurrent weights:
64 x 64 = 4096

Bias:
64

Recurrent parameters:
704 + 4096 + 64 = 4864

Dense parameters:
64 x 96 + 96 = 6240

Total:
4864 + 6240 = 11104

### 6.2 LSTM

LSTM contains four parameter groups corresponding
to the input gate, forget gate, output gate,
and candidate cell state.

Input weights:
11 x 256 = 2816

Recurrent weights:
64 x 256 = 16384

Bias:
256

Recurrent parameters:
2816 + 16384 + 256 = 19456

Dense parameters:
6240

Total:
19456 + 6240 = 25696

### 6.3 GRU

The Keras GRU implementation uses reset_after=True,
which includes two bias vectors.

Input weights:
11 x 192 = 2112

Recurrent weights:
64 x 192 = 12288

Bias:
2 x 192 = 384

Recurrent parameters:
2112 + 12288 + 384 = 14784

Dense parameters:
6240

Total:
14784 + 6240 = 21024

### 6.4 Parameter Verification

| Model | Manual Count | Keras Count | Match |
|---|---:|---:|---|
| SimpleRNN | 11104 | 11104 | Yes |
| LSTM | 25696 | 25696 | Yes |
| GRU | 21024 | 21024 | Yes |

Input and dropout layers contain no trainable
parameters.

All three architectures passed parameter count,
output shape, and finite prediction checks.

## 7. Training Configuration

| Hyperparameter | Value |
|---|---|
| Random Seed | 42 |
| Hidden Units | 64 |
| Dropout | 0.2 |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Maximum Epochs | 50 |
| Loss Function | MSE |
| Initial Optimizer | Adam |
| Gradient Clipnorm | 1.0 |
| Early Stopping Monitor | val_loss |
| Early Stopping Patience | 10 |
| Restore Best Weights | True |
| Shuffle | False |

Early stopping monitors validation loss and restores
the best model weights to reduce overfitting.

## 8. Neural Architecture Comparison

All three architectures were initially trained
using Adam under the same training configuration.

| Model | Parameters | MAE (kWh) | RMSE (kWh) | R2 |
|---|---:|---:|---:|---:|
| SimpleRNN | 11104 | 11.2237 | 17.4493 | 0.6776 |
| LSTM | 25696 | 10.4097 | 17.1504 | 0.6885 |
| GRU | 21024 | 11.3122 | 17.8379 | 0.6630 |

| Model | Epochs Trained | Best Epoch | Best Val Loss | Time (s) |
|---|---:|---:|---:|---:|
| SimpleRNN | 47 | 37 | 0.257430 | 179.13 |
| LSTM | 25 | 15 | 0.248687 | 102.37 |
| GRU | 29 | 19 | 0.269023 | 116.17 |

LSTM achieved the lowest validation MAE and RMSE
and the highest validation R2 among the three
initial architectures.

## 9. Learning Curve Analysis

### SimpleRNN

Training loss decreased throughout training, with
some fluctuations during later epochs.

The best validation loss occurred at epoch 37.
Early stopping terminated training at epoch 47.

### LSTM

Training loss decreased substantially during the
initial epochs.

The best validation loss occurred at epoch 15.
Training stopped at epoch 25, and the best weights
were restored.

### GRU

GRU demonstrated a generally smooth reduction in
training loss.

Validation performance plateaued during later
epochs, with the best validation loss at epoch 19.

Training stopped at epoch 29.

Validation loss being lower than training loss may
partly reflect dropout being active during training
but disabled during validation. Differences between
the training and validation periods may also contribute.

## 10. Optimizer Comparison

LSTM was selected for an initial controlled
optimizer comparison because it achieved the
best validation results among the three architectures.

The compared optimizers were:

- SGD
- SGD with Momentum (0.9)
- Adam

All other major training settings were held constant.

| Optimizer | MAE (kWh) | RMSE (kWh) | R2 |
|---|---:|---:|---:|
| SGD | 21.1027 | 25.7234 | 0.2993 |
| SGD + Momentum | 15.0800 | 22.1037 | 0.4826 |
| Adam | 10.4097 | 17.1504 | 0.6885 |

| Optimizer | Epochs | Best Epoch | Best Val Loss | Time (s) |
|---|---:|---:|---:|---:|
| SGD | 50 | 50 | 0.559450 | 175.78 |
| SGD + Momentum | 50 | 50 | 0.413079 | 184.07 |
| Adam | 25 | 15 | 0.248687 | 102.37 |

Adding momentum reduced validation MAE by
approximately 28.54% compared with standard SGD.

Adam reduced validation MAE by approximately
50.67% compared with standard SGD.

Both SGD variants reached the maximum epoch limit,
with their best validation loss occurring at
the final epoch.

Adam achieved the strongest initial results under
the selected configuration. Further optimizer-specific
learning rate tuning is reserved for Phase 4.

## 11. GradientTape Demonstration

A manual training step was implemented using
TensorFlow GradientTape.

The demonstration used:

- A freshly initialized LSTM model
- 64 training samples
- Adam optimizer
- Learning rate of 0.001
- Mean Squared Error
- Gradient clipnorm of 1.0

The manual training procedure included:

1. Forward propagation.
2. Loss calculation.
3. Gradient computation.
4. Gradient validation.
5. Gradient norm inspection.
6. Weight update.
7. Loss evaluation after the update.

| Metric | Result |
|---|---:|
| Loss Before Update | 1.923288 |
| Loss After Update | 1.893785 |
| Loss Reduction | 1.534% |
| Global Gradient Norm Before | 0.410749 |
| Global Gradient Norm After | 0.410749 |

The loss decreased after a single manual weight
update, demonstrating successful gradient-based
optimization on the selected training batch.

Gradient clipping was configured to limit the norm
of each gradient tensor to 1.0.

No clipping was required during this particular
step because the gradients were already below
the clipping threshold.


### 11.1 Controlled Gradient Clipping Verification

A controlled experiment was conducted to verify
the behavior of per-tensor gradient clipping
with a clipnorm threshold of 1.0.

Two synthetic gradient vectors were tested:

- Small gradient: [0.3, 0.4]
- Large gradient: [3.0, 4.0]

| Gradient | Norm Before | Norm After | Clipping Applied |
|---|---:|---:|---|
| Small | 0.5 | 0.5 | No |
| Large | 5.0 | 1.0 | Yes |

The small gradient remained unchanged because
its norm was below the clipping threshold.

The large gradient was scaled from [3.0, 4.0]
to [0.6, 0.8], reducing its norm by 80%.

The actual clipping behavior of the Keras SGD
optimizer was independently verified using
a controlled variable update.

All assertions passed successfully.

This experiment confirms that the clipping
mechanism limits excessive gradient norms
while preserving smaller gradients.

The experiment uses synthetic gradients and
does not imply that exploding gradients occurred
during actual model training.

Implementation:
tests/test_gradient_clipping.py

Results:
outputs/neural/gradient_clipping_results.json


## 12. Experiment Tracking

Five training experiments were recorded in:

experiments/phase3_experiment_log.csv

The experiment log contains architecture details,
training configurations, parameter counts,
validation metrics, training duration, and
best epoch information.

### 12.1 Baseline Comparison

The neural models were compared against the
reproduced Phase 2 baseline results using the
agreed experimental protocol.

All models were evaluated on 53 validation
windows, with 96 input steps, 96 forecast
steps, and 11 input features.

| Model | Optimizer | MAE (kWh) | RMSE (kWh) | R2 |
|---|---|---:|---:|---:|
| LSTM | Adam | 10.4097 | 17.1504 | 0.6885 |
| SimpleRNN | Adam | 11.2237 | 17.4493 | 0.6776 |
| GRU | Adam | 11.3122 | 17.8379 | 0.6630 |
| Ridge Regression | N/A | 12.5798 | 18.8115 | 0.6253 |
| LSTM | SGD Momentum | 15.0800 | 22.1037 | 0.4826 |
| Seasonal Naive | N/A | 15.4546 | 29.0386 | 0.1070 |
| LSTM | SGD | 21.1027 | 25.7234 | 0.2993 |
| Last Value | N/A | 31.0561 | 41.6237 | -0.8347 |

### 12.2 Improvement over the Strongest Baseline

Ridge Regression was the strongest baseline,
with a validation MAE of 12.5798 kWh.

All three neural architectures trained with
Adam achieved lower validation MAE.

| Neural Model | MAE Reduction vs Ridge |
|---|---:|
| LSTM | 17.25% |
| SimpleRNN | 10.78% |
| GRU | 10.08% |

LSTM with Adam achieved the best initial
validation performance, reducing MAE by
17.25% compared with Ridge Regression.

These results support the potential benefit
of recurrent neural networks for the energy
forecasting task.

### 12.3 Evaluation Consistency Verification

A consistency verification was conducted
between the baseline data pipeline and the
prepared neural model datasets.

The following checks were performed:

- Identical training input arrays.
- Identical training target arrays.
- Identical validation input arrays.
- Identical validation target arrays.
- Matching target mean and scale.
- Matching MAE calculations.
- Matching RMSE calculations.
- Matching R2 calculations after aligning
  numerical precision.

The initial R2 difference was approximately
1.39e-7 due to float32 versus float64
numerical precision.

After converting both metric inputs to
float64, the R2 results matched exactly.

All nine verification checks passed,
with numerical precision aligned for R2.

No model retraining was required.

The test set was not evaluated and remains
reserved for final evaluation.

These findings are preliminary validation
results based on a single random seed and
the current training configurations.


## 13. Limitations and Future Work

- Experiments used a single random seed.
- Hidden units and dropout were not extensively tuned.
- Optimizers were compared at one learning rate.
- SGD variants may benefit from additional tuning.
- Final test-set evaluation was not performed.
- Validation results are preliminary.
- - - Baseline comparison will be added after
  verification of the evaluation protocol.
## 14. Conclusion

Phase 3 implemented and trained three recurrent
neural network architectures for 24-hour electricity
consumption forecasting.

Manual parameter calculations matched the Keras
parameter counts for all architectures.

The GradientTape demonstration successfully
reduced the loss after one manual training step.

LSTM with Adam achieved the best initial validation
performance, with an MAE of 10.4097 kWh,
an RMSE of 17.1504 kWh, and an R2 of 0.6885.

These results provide a foundation for further
hyperparameter optimization, ablation studies,
and final evaluation in Phase 4.


## Appendix A — Learning Curves

### A.1 SimpleRNN — Adam

![SimpleRNN Learning Curve](../outputs/neural/simplernn_adam_learning_curve.png)

### A.2 LSTM — Adam

![LSTM Learning Curve](../outputs/neural/lstm_adam_learning_curve.png)

### A.3 GRU — Adam

![GRU Learning Curve](../outputs/neural/gru_adam_learning_curve.png)

### A.4 LSTM — SGD

![LSTM SGD Learning Curve](../outputs/neural/lstm_sgd_learning_curve.png)

### A.5 LSTM — SGD with Momentum

![LSTM SGD Momentum Learning Curve](../outputs/neural/lstm_sgd_momentum_learning_curve.png)


## Saved artifact reconciliation (corrected release)

The original Phase 3 experiment results above remain historical records. The current archive contains later Adam artifacts with the following independently verified validation MAE and parameter counts:

| Saved artifact | Validation MAE (kWh) | Parameters | Log ID |
|---|---:|---:|---|
| lstm_adam.keras | 10.3814 | 25,696 | P3-007 |
| simplernn_adam.keras | 12.0013 | 11,104 | P3-008 |
| gru_adam.keras | 11.3122 | 21,024 | P3-006 |

The SGD and momentum results match P3-005/P3-004. The timestamps and authors of the later artifacts were not recorded in their result JSON, so these log fields remain blank. No training history has been invented. See `experiments/saved_model_audit.json` and `experiments/phase3_experiment_log.csv`.
