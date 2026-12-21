# Generalization — shared model for different industrial meters

This extension keeps the original UCI/Keras 3-seed LSTM and all its original outputs. The shared neural forecasting model is independent and requires only a timestamp and electricity consumption. Missing reactive power and CO2 are not filled with fictional zero values.

## Dataset and split

- UCI Steel Industry Energy Consumption: original 2018 steel plant with 15-minute energy measurements. The original chronological train/validation/test splits are retained exactly. For UCI training, every fourth saved stride-one training window is used.
- KIT, Huber et al., DOI 10.5445/IR/1000098027 (CC BY 4.0): 28 German company load series, 15-minute average power, converted to kWh. The actual raw file is included in data/external. A category row is metadata and skipped. Fixed seed 42 assigns **17** companies to training, **5** whole companies to validation and **6** whole companies to final unseen-site testing. Last 15% of each training company's valid chronology is also held out as a seen-site future test. No window crosses a gap, split or meter boundary. Missing, duplicate, negative and off-grid observations are excluded.
- 61,223 training windows from 18 sites total; six validation sites including UCI and five German companies. External unseen holdout: 2,996 windows. The exact meter inventory and splits are recorded in the manifest. The 50-plant Zenodo candidate could not be downloaded and was not used.

## Architecture

96 historical interval kWh values and ten deterministic calendar features (106 inputs total). Each history is scaled by its own past-only mean/peak-based factor to transfer across meter sizes. The neural model uses one hidden dense ReLU layer with 96 units and a 96-output direct forecast. Ridge and MLP candidates were trained on log1p normalized targets (bounded at 20 for training stability). The learned prediction and previous-day profile were blended by a validation-only grid search. Frozen choice: MLP epoch 17 plus 50% yesterday-profile blend. Inference reverses relative scaling and produces nonnegative kWh. A fully zero history produces zero with an explicit warning. This is a portable MLP extension, not retraining of the existing LSTM. Raw model weights and browser weights are both supplied.

## Actual results (frozen held-out evaluations)

| Evaluation | Shared model macro MAE (kWh) | Yesterday macro MAE | Shared macro WAPE | Yesterday macro WAPE |
|---|---:|---:|---:|---:|
| Six completely unseen German companies | 19.1882 | 22.7700 | 41.8994% | 41.9532% |
| Seventeen seen companies, future period | 20.7453 | 24.9381 | 42.3945% | 49.1841% |
| Original UCI held-out test | 12.6820 | 14.8054 | 51.0699% | 59.6206% |

Company-equal macro averaging is used (mean of each company's metric). WAPE = sum of absolute errors / sum of actual energy × 100, then averaged over meters. The shared model reduced unseen-company macro MAE by 15.73%, and improved 5 of 6 companies; unseen-company WAPE was nearly tied with yesterday baseline. UN_3 was worse than persistence (1.25 vs 0.59 kWh MAE). The original specialized LSTM remains better on its original test domain (served MAE 11.2200 kWh). Neither model guarantees accuracy on every unseen site. No test metrics were used for model selection. Per-site tables and all validation trials are in experiments/generalization.

## Use

- Compact app: `python -m streamlit run app/app.py` (default General mode, switch to specialized Steel mode).
- Full dashboard: `python -m streamlit run app/dashboard.py` then General Forecast (screen 8).
- CLI: `python -m src.generalization --csv data/general_demo.csv --date-col timestamp --energy-col energy_kWh --output forecast.csv`
- Public browser demo: https://greentrade-ai-forecast.dependableraspberry64.chatgpt.site (general mode and original specialized Steel mode). The complete Streamlit business dashboard remains a local application.
- Reproduce training: `python -m scripts.train_generalization --epochs 18` (may overwrite generalized artifacts; original LSTM files unaffected).

Accepted numeric inputs: nonnegative finite energy (kWh per interval) or mean power (kW), one meter, consecutive timestamps at 1/3/5/15/30/60 minutes. Specify start/end timestamp convention. Fine-grained data is summed to 15-minute intervals. Coarse data is uniformly apportioned to 15 minutes and forecasts returned at original cadence; intrainterval peaks are not observed and other cadences were not independently trained or validated. At least 24 complete hours are required. No monthly or daily readings are supported, and the model cannot infer future plant starts from an all-zero history. Any new domain should be evaluated against actual future readings before operational use.

The generalized model and browser inference were run against real data locally. Seven generalization unit tests and seven dashboard core tests passed. No full TensorFlow/Streamlit UI execution in this environment; the original specialist has not been retrained.
