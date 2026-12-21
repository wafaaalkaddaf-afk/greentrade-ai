from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_and_validate
from src.predict import predict_csv, preprocess_raw_rows


def test_inference_preprocessing_matches_prepared_shape():
    root = Path(__file__).resolve().parents[1]
    raw = pd.read_csv(root / "data" / "raw" / "Steel_industry_data.csv").tail(96).copy()
    X = preprocess_raw_rows(raw, root)
    assert X.shape == (1, 96, 11)
    assert np.isfinite(X).all()


def test_inference_preprocessing_does_not_double_shift_validated_frame():
    root = Path(__file__).resolve().parents[1]
    csv_path = root / "data" / "raw" / "Steel_industry_data.csv"
    raw = pd.read_csv(csv_path).tail(96).copy()
    validated = load_and_validate(csv_path, expected_rows=None).tail(96).reset_index(drop=True)
    X_raw = preprocess_raw_rows(raw, root)
    X_val = preprocess_raw_rows(validated, root)
    assert np.allclose(X_raw, X_val)


def test_predict_csv_runs_end_to_end():
    root = Path(__file__).resolve().parents[1]
    result = predict_csv(root / "data" / "raw" / "Steel_industry_data.csv", root=root)
    assert len(result["forecast_kWh"]) == 96
    assert np.isfinite(result["forecast_kWh"]).all()
    assert 1 <= result["peak_step"] <= 96
    assert result["inference_time_ms"] >= 0.0
