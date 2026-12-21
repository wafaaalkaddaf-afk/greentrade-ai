# Corrected release - GreenTrade AI

This copy preserves the uploaded model weights, historical experiment records, and prepared arrays. No neural training or test-driven model reselection was performed.

## Corrections

- **Phase 3:** P3-001..005 are retained unchanged in their original measurement fields. P3-006..008 reconcile the current saved Adam artifacts and their actual training histories; dates/authors were not present in the saved results and are blank. The five current artifact parameter counts and validation MAEs were independently verified by a NumPy forward pass using their serialized HDF5 weights. Run `python scripts/sync_phase3_artifacts.py` after future intentionally completed training runs.
- **Phase 4:** all 21 logged experiment records were retained. The CSV header now matches the writer (including optional historical blank test columns). The training runner uses train/validation only; held-out evaluation is separate. A fresh final selection compares observed validation candidates, while a partially or fully completed historical final experiment resumes its frozen settings. The 128-unit, lr=0.001 single-factor trial achieved 9.2886 validation MAE; the historical combined 128-unit, lr=0.003 trial achieved 9.8975 and was frozen before the existing test evaluation. The release does not claim the combination was the globally best observed configuration.
- **Deployment:** both CLI and Streamlit default to all three frozen seed models. Normal and UCI midnight timestamps are supported, with an explicit override for ambiguous files. Input rows are validated, ordered, then the latest 96 are taken. Forecasts are averaged, inverse-scaled, and floored at zero. The previously evaluated raw ensemble MAE remains 11.2207 kWh. Applying the serving rule to its frozen test predictions floors 3 of 5,088 values, giving MAE 11.2200 kWh, RMSE 18.1096, R² 0.6671. That separate metric describes an engineering constraint, not a new model selection result.
- **Demo:** `data/demo_window.csv` reconstructs the first training window from the original stored standardized values and saved scalers. It is a convenience input, not a new raw dataset.
- **Evaluation:** the evaluator uses the supplied prepared arrays, requires all three final seeds, and records both original and deployment-postprocessed metrics. It does not silently average fewer models or overwrite the model artifacts.
- **Documents:** report and slides include the Gaussian-noise ablations, selection qualification, saved-model reconciliation, and corrected inference description. The original historical latency benchmark remains in the log, but its model count was not recorded; it cannot establish new ensemble latency.

## Run the corrected demo

From the repository root in Python 3.10–3.12:

```powershell
python -m pip install -r requirements.txt
python -m src.predict --csv data/demo_window.csv --json
python -m streamlit run app/app.py
```

Upload `data/demo_window.csv` to the app; choose Auto-detect or Normal timestamps. The full original CSV is not distributed; `python data/download_data.py` downloads it for training and EDA.

For tests:

```powershell
python -m pytest -q
```

## Validation scope

The Python modules compile. The packaged model weights were inspected directly, with an independent NumPy implementation of the recurrent layers reproducing saved validation metrics and frozen held-out ensemble metrics. Ten dependency-free regression checks passed by direct execution, including timestamp handling and mock ensemble forwarding (not a complete pytest run). The reconstructed demo input matches its original prepared sequence within floating-point tolerance. TensorFlow, pytest, and Streamlit were not installed in the review environment; a complete TensorFlow/Streamlit run and new latency benchmark are still required on the team's installed environment. No claim is made that retraining was performed or that the live UI was run here.

## Merged team dashboard

Both new team files from the second archive were retained and corrected. The dashboard is now started via `python -m streamlit run app/dashboard.py`; the compact app remains `app/app.py`. See `docs/dashboard.md` for the seven features, the emission-ratio correction, upload and scenario fixes, public compact demo link, and validation results. Seven new unit tests passed; the independent NumPy check reproduced the deployed ensemble metrics. No live Streamlit execution or retraining was performed.

## Generalization extension

A separately trained shared model, real KIT external dataset, disjoint company holdout, portable model weights, and general forecast UI were added. Original model weights are retained. See [docs/generalization.md](docs/generalization.md) and the actual evidence in experiments/generalization.
