# Seven-screen GreenTrade dashboard

This release integrates both new team files (`app/core.py`, `app/dashboard.py`) with the previous corrected forecasting release. All original weights, prepared arrays, and historical experiments are preserved. The included technical report and slides cover the neural forecasting core; the new scenario dashboard is documented here.

## Run

Use Python 3.10–3.12 with the pinned requirements, from the repository root:
```bash
python -m pip install -r requirements.txt
python -m streamlit run app/dashboard.py
```

The original compact app is still available with `python -m streamlit run app/app.py`. The public compact forecasting demo is https://greentrade-ai-forecast.dependableraspberry64.chatgpt.site. The included `web_demo/` directory contains its portable JS source and model weights; no hosting credentials or deployment metadata are included. The **seven-screen Streamlit app is not deployed at that URL**.

## Corrections

- The three final seeds (42, 43, 44) are required, averaged, inverse-scaled, and floored at zero. The dashboard displays original ensemble and served ensemble metrics separately; individual-seed metrics are raw. The validation comparison now uses the reconciled P3-006 to P3-008 saved-artifact rows.
- Upload any uninterrupted CSV of at least 96 readings with the timestamp and all six required numeric model channels. Normal timestamps and the original UCI midnight convention are supported. The input is the latest 96 readings. No scaler refitting occurs; no MAE is claimed for unknown future observations. A sample CSV and downloadable 96-step forecast are included.
- The carbon ratio is calculated on identical, unique timestamps from stride-one training inputs, not on mismatched overlapping X and y. The final 96 training target-only rows are excluded from both totals. Result: 296.7500 tCO2 / 700,677.51 kWh × 1000 = 0.423519 kg CO2/kWh over 24,432 unique observations. This is the dataset ratio, not a certified grid factor.
- Load-shift scenarios check daily energy conservation and the original peak-demand cap. Zero load or no peak band is handled without dividing by zero or failing. The tariff is the team's illustrative table, applied to the historical 2018 profile, not a verified bill.
- Solar generation respects the array nameplate limit; export is not valued. Carbon valuation is illustrative electricity-only arithmetic and not an estimate of a CBAM obligation. User-selected simulator and calculator settings are retained for the download report.
- Uploads are not stored in the shared Streamlit cache. Example and held-out bundles use the same frozen models. Uploaded forecasts remain separate from the business-scenario screens.

## Verification in the review environment

`python -m unittest discover -s tests -p test_dashboard_core.py -v`: 7 passed.

`python -m scripts.verify_dashboard`: independent NumPy forward pass on the packaged browser weights (exported previously from the three final Keras files). Tests verify the dashboard bundle, scenario results, sample upload and generated report. The same frozen test windows give served ensemble MAE 11.22003555 kWh, RMSE 18.10957909 kWh, raw ensemble MAE 11.22073269 kWh; 3 of 5,088 negative values were clipped. No models were retrained. The review environment did not have TensorFlow, Streamlit or pytest, so the live full Streamlit UI and entire pytest suite still require a run in the team's environment.
