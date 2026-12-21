"""Raw-input inference pipeline for GreenTrade AI forecasts."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data import NUMERIC_HISTORY, CALENDAR_FEATURES, engineer_features, load_and_validate


ROOT = Path(__file__).resolve().parents[1]


def _load_scalers(root: Path) -> tuple[StandardScaler, StandardScaler]:
    with np.load(root / "outputs" / "scaler_parameters.npz") as scaler:
        target_mean = scaler["target_mean"]
        target_scale = scaler["target_scale"]
        other_mean = scaler["other_mean"]
        other_scale = scaler["other_scale"]

    target_scaler = StandardScaler()
    target_scaler.mean_ = target_mean
    target_scaler.scale_ = target_scale
    target_scaler.var_ = target_scale ** 2
    target_scaler.n_features_in_ = len(target_mean)

    other_scaler = StandardScaler()
    other_scaler.mean_ = other_mean
    other_scaler.scale_ = other_scale
    other_scaler.var_ = other_scale ** 2
    other_scaler.n_features_in_ = len(other_mean)
    return target_scaler, other_scaler


def normalize_inference_rows(
    frame: pd.DataFrame,
    timestamps_adjusted: bool | None = None,
) -> pd.DataFrame:
    """Validate meter readings and normalize raw UCI midnight timestamps."""
    required = {"date", *NUMERIC_HISTORY}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing inference columns: {missing}")

    frame = frame.copy()
    if timestamps_adjusted is None and frame.attrs.get("timestamps_adjusted"):
        timestamps_adjusted = True
    if not pd.api.types.is_datetime64_any_dtype(frame["date"]):
        frame["date"] = pd.to_datetime(
            frame["date"], format="mixed", dayfirst=True, errors="coerce"
        )
    if frame["date"].isna().any():
        raise ValueError("Unparseable timestamps found.")
    if frame["date"].dt.tz is not None:
        raise ValueError("Use local timezone-naive 15-minute meter timestamps.")

    for column in NUMERIC_HISTORY:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if not np.isfinite(frame[NUMERIC_HISTORY].to_numpy(dtype=float)).all():
        raise ValueError("Missing, non-numeric or non-finite meter readings found.")

    def is_consecutive(dates: pd.Series) -> bool:
        return not dates.duplicated().any() and (
            dates.diff().dropna() == pd.Timedelta(minutes=15)
        ).all()

    original = frame["date"]
    shifted = original.copy()
    midnight = (
        (original.dt.hour == 0)
        & (original.dt.minute == 0)
        & (original.dt.second == 0)
    )
    if "NSM" in frame:
        nsm = pd.to_numeric(frame["NSM"], errors="coerce")
        expected_nsm = (
            original.dt.hour * 3600
            + original.dt.minute * 60
            + original.dt.second
        )
        if not nsm.eq(expected_nsm).all():
            raise ValueError("NSM does not agree with the time of day.")
    shifted.loc[midnight] += pd.Timedelta(days=1)

    if timestamps_adjusted is True:
        dates = original
    elif timestamps_adjusted is False:
        dates = shifted
    elif is_consecutive(original):
        dates = original
    elif is_consecutive(shifted):
        dates = shifted
    elif is_consecutive(original.sort_values()):
        dates = original
    elif is_consecutive(shifted.sort_values()):
        dates = shifted
    else:
        raise ValueError("Inference rows must be exactly 15 minutes apart.")

    frame["date"] = dates
    frame = frame.sort_values("date").reset_index(drop=True)
    if not is_consecutive(frame["date"]):
        raise ValueError(
            "Inference rows must be exactly 15 minutes apart, with no duplicates."
        )
    frame.attrs["timestamps_adjusted"] = True
    return frame


def preprocess_raw_rows(
    frame: pd.DataFrame,
    root: Path = ROOT,
    timestamps_adjusted: bool | None = None,
) -> np.ndarray:
    """Transform 96 raw rows using the same feature engineering and saved scalers."""
    expected = 96
    if len(frame) != expected:
        raise ValueError(f"Inference requires exactly {expected} raw rows; found {len(frame)}.")

    required = {"date", "NSM", *NUMERIC_HISTORY}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing inference columns: {missing}")

    if timestamps_adjusted is None:
        timestamps_adjusted = bool(frame.attrs.get("timestamps_adjusted", False))

    frame = frame.copy()
    already_datetime = pd.api.types.is_datetime64_any_dtype(frame["date"])
    if not already_datetime:
        frame["date"] = pd.to_datetime(frame["date"], dayfirst=True, errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("Unparseable timestamps found.")

    if not timestamps_adjusted:
        # Only shift NSM == 0 when dates are still in raw UCI order (not already 15-min monotonic).
        raw_intervals = frame["date"].diff().dropna()
        already_ordered_15m = already_datetime and len(raw_intervals) > 0 and (
            raw_intervals == pd.Timedelta(minutes=15)
        ).all()
        if not already_ordered_15m:
            midnight = pd.to_numeric(frame["NSM"], errors="coerce").eq(0)
            frame.loc[midnight, "date"] = frame.loc[midnight, "date"] + pd.Timedelta(days=1)

    frame = frame.sort_values("date").reset_index(drop=True)
    intervals = frame["date"].diff().dropna()
    if len(intervals) and not (intervals == pd.Timedelta(minutes=15)).all():
        raise ValueError("Inference rows must be exactly 15 minutes apart.")

    target_scaler, other_scaler = _load_scalers(root)
    engineered = engineer_features(frame.copy())
    numeric = engineered[NUMERIC_HISTORY].to_numpy(dtype=np.float64)
    calendar = engineered[CALENDAR_FEATURES].to_numpy(dtype=np.float64)

    numeric_scaled = np.empty_like(numeric, dtype=np.float32)
    numeric_scaled[:, :1] = target_scaler.transform(numeric[:, :1])
    numeric_scaled[:, 1:] = other_scaler.transform(numeric[:, 1:])
    return np.concatenate([numeric_scaled, calendar], axis=1)[None, ...].astype(np.float32)


def predict_sequence(
    raw_rows: pd.DataFrame,
    model_path: str | Path | None = None,
    root: Path = ROOT,
    timestamps_adjusted: bool | None = None,
) -> dict:
    """Predict the next 96 kWh values and return the elapsed inference time."""
    import tensorflow as tf

    if model_path is not None:
        model_path = Path(model_path)
    else:
        model_path = root / "models" / "final_seed42.keras"
        if not model_path.exists():
            model_path = root / "experiments" / "phase4" / "final_seed42.keras"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Final model not found. Train it with: python -m src.run_experiments --stage final"
        )

    X = preprocess_raw_rows(raw_rows, root, timestamps_adjusted=timestamps_adjusted)
    model = tf.keras.models.load_model(model_path)
    with np.load(root / "outputs" / "scaler_parameters.npz") as scaler:
        mean = float(scaler["target_mean"].item())
        scale = float(scaler["target_scale"].item())

    start = time.perf_counter()
    scaled = model.predict(X, verbose=0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    forecast = (scaled.reshape(-1) * scale + mean).astype(float).tolist()
    if len(forecast) != 96:
        raise RuntimeError(f"Model returned {len(forecast)} values; expected 96.")
    return {
        "forecast_kWh": forecast,
        "peak_kWh": max(forecast),
        "peak_step": int(np.argmax(forecast) + 1),
        "inference_time_ms": elapsed_ms,
        "model": str(model_path),
        "confidence": "No calibrated probabilistic confidence interval is available for this point forecast.",
    }


def predict_csv(
    csv_path: str | Path,
    model_path: str | Path | None = None,
    root: Path = ROOT,
) -> dict:
    frame = load_and_validate(csv_path, expected_rows=None)
    if len(frame) < 96:
        raise ValueError("CSV must contain at least 96 consecutive raw observations.")
    return predict_sequence(
        frame.tail(96).reset_index(drop=True),
        model_path=model_path,
        root=root,
        timestamps_adjusted=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="CSV containing at least 96 raw observations")
    parser.add_argument("--model", default=None, help="Optional final .keras model")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    result = predict_csv(args.csv, args.model)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Peak forecast: {result['peak_kWh']:.3f} kWh at step {result['peak_step']}")
        print(f"Inference time: {result['inference_time_ms']:.3f} ms")
        print("Forecast (kWh):")
        print(", ".join(f"{value:.3f}" for value in result["forecast_kWh"]))


if __name__ == "__main__":
    main()
