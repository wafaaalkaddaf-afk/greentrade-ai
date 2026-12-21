# GreenTrade AI

## 24-Hour Steel-Plant Electricity Forecasting

---

## The problem

- Plant operations need a next-day load plan
- Underforecasting: surprise peaks and higher bills
- Overforecasting: unnecessary changes
- Metric: MAE in kWh

---

## Data and pipeline

- 35,040 readings at 15-minute resolution
- 96-step input and 96-step forecast
- 11 features
- Chronological 70/15/15 split
- Training-only StandardScaler

---

## Baselines

- Seasonal naive: 14.8054 kWh test MAE
- Last value: 21.3817 kWh test MAE
- Ridge: 14.2311 kWh test MAE

---

## Neural models

- SimpleRNN: 11,104 parameters
- LSTM: 25,696 parameters
- GRU: 21,024 parameters
- Dropout, early stopping, gradient clipping

---

## Experiments

- Learning rate
- Batch size
- SGD, momentum SGD, Adam
- Units
- Dropout
- Activation
- GRU/LSTM
- Calendar features
- Shuffle
- Gaussian noise (0.02 and 0.05): validation MAE 10.490 / 10.352 kWh, vs 10.312 reference
- Frozen combined MAE 9.898 vs best individual validation trial 9.289 kWh

---

## Results

- Three-seed validation MAE: 10.1529 ± 0.3098 kWh
- Three-seed test MAE: 11.4080 ± 0.3853 kWh
- Ensemble test MAE: 11.2207 kWh
- Ensemble test RMSE: 18.1097 kWh
- Ensemble R²: 0.6671

---

## Failure analysis

- Most common: peak underprediction
- Second: low-load overprediction and rapid transitions
- Proposed fix: weekly/multi-scale context plus peak-transition oversampling

---

## Inference demo

- Upload 96 raw rows
- Training-identical preprocessing
- 96-step forecast
- Three-seed ensemble, nonnegative kWh forecast, peak and live prediction time
- Clipped ensemble test MAE 11.2200 kWh (3 negative steps floored)

---

## Limitations

- One plant and one year
- Test period may differ from training
- Decision-support only
- Not certified forecasting or emissions verification

---

## Team and reproducibility

- Repository, report and slides included
- Fixed seeds and pinned dependencies
- Commands documented in README
