from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from src.data import NUMERIC_HISTORY
from src.predict import normalize_inference_rows, predict_csv, predict_frame, preprocess_raw_rows, resolve_model_paths

ROOT = Path(__file__).resolve().parents[1]


def sample_rows(n=96):
    frame = pd.DataFrame({"date": pd.date_range("2018-01-01 00:15", periods=n, freq="15min")})
    frame["NSM"] = frame.date.dt.hour * 3600 + frame.date.dt.minute * 60
    for col in NUMERIC_HISTORY:
        frame[col] = 1.0
    return frame


def test_normal_and_uci_strings_match_adjusted():
    frame = sample_rows()
    normal = frame.assign(date=frame.date.dt.strftime("%d/%m/%Y %H:%M"))
    uci = frame.assign(date=frame.date.mask(frame.NSM == 0, frame.date - pd.Timedelta(days=1)).dt.strftime("%d/%m/%Y %H:%M"))
    expected = preprocess_raw_rows(frame, ROOT)
    assert expected.shape == (1, 96, 11)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(preprocess_raw_rows(normal, ROOT), expected)
    np.testing.assert_allclose(preprocess_raw_rows(uci, ROOT), expected)
    np.testing.assert_allclose(preprocess_raw_rows(normal.drop(columns="NSM"), ROOT), expected)


def test_bad_readings_and_gaps_rejected():
    frame = sample_rows()
    frame.loc[0, NUMERIC_HISTORY[0]] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        preprocess_raw_rows(frame, ROOT)
    with pytest.raises(ValueError, match="15 minutes"):
        normalize_inference_rows(sample_rows().drop(index=10))


def test_three_seed_ensemble_and_nonnegative_forecast(monkeypatch):
    seen = []
    mean = np.load(ROOT / "outputs" / "scaler_parameters.npz")["target_mean"].item()
    scale = np.load(ROOT / "outputs" / "scaler_parameters.npz")["target_scale"].item()
    forecasts = {42: -10.0, 43: 1.0, 44: 3.0}

    def load_model(path, compile=False):
        seed = int(Path(path).stem[-2:])
        seen.append(seed)
        values = np.full((1, 96), 5.0, dtype=np.float32)
        values[0, 0] = forecasts[seed]
        return SimpleNamespace(predict=lambda X, verbose=0: (values-mean)/scale)

    monkeypatch.setitem(sys.modules, "tensorflow", SimpleNamespace(keras=SimpleNamespace(models=SimpleNamespace(load_model=load_model))))
    raw = sample_rows(100).sample(frac=1, random_state=42)
    result = predict_frame(raw, root=ROOT)
    assert seen == [42, 43, 44]
    assert result["forecast_kWh"][0] == 0.0
    assert result["negative_steps_clipped"] == 1
    np.testing.assert_allclose(result["forecast_kWh"][1:], 5.0, atol=1e-5)


def test_all_seeds_required(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_model_paths(tmp_path)


def test_predict_csv_runs_end_to_end(tmp_path):
    pytest.importorskip("tensorflow")
    path = tmp_path / "sample.csv"
    sample_rows().to_csv(path, index=False, date_format="%d/%m/%Y %H:%M")
    result = predict_csv(path, root=ROOT)
    assert len(result["forecast_kWh"]) == 96
    assert np.isfinite(result["forecast_kWh"]).all()
    assert min(result["forecast_kWh"]) >= 0
    assert len(result["model_paths"]) == 3
