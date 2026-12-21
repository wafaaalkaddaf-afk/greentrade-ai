"""Raw-input inference pipeline for GreenTrade AI forecasts."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data import NUMERIC_HISTORY, CALENDAR_FEATURES, engineer_features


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


FINAL_SEEDS = (42, 43, 44)


def normalize_inference_rows(frame: pd.DataFrame, timestamps_adjusted: bool | None = None) -> pd.DataFrame:
    """Validate measurements and normalize either conventional or raw UCI timestamps.

    In auto mode, prefer the interpretation that preserves an already consecutive
    input sequence. Explicitly pass False for known raw UCI or True for corrected
    timestamps when an unordered file is ambiguous.
    """
    required = {"date", *NUMERIC_HISTORY}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing inference columns: {missing}")
    frame = frame.copy()
    if timestamps_adjusted is None and frame.attrs.get("timestamps_adjusted"):
        timestamps_adjusted = True
    if not pd.api.types.is_datetime64_any_dtype(frame["date"]):
        frame["date"] = pd.to_datetime(frame["date"], format="mixed", dayfirst=True, errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("Unparseable timestamps found.")
    if frame["date"].dt.tz is not None:
        raise ValueError("Use local timezone-naive 15-minute meter timestamps.")
    for col in NUMERIC_HISTORY:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if not np.isfinite(frame[NUMERIC_HISTORY].to_numpy(dtype=float)).all():
        raise ValueError("Missing, non-numeric or non-finite meter readings found.")

    def consecutive(dates):
        return not dates.duplicated().any() and (dates.diff().dropna() == pd.Timedelta(minutes=15)).all()

    original = frame["date"]
    shifted = original.copy()
    midnight = (original.dt.hour == 0) & (original.dt.minute == 0) & (original.dt.second == 0)
    if "NSM" in frame:
        nsm = pd.to_numeric(frame["NSM"], errors="coerce")
        if not nsm.eq(original.dt.hour * 3600 + original.dt.minute * 60 + original.dt.second).all():
            raise ValueError("NSM does not agree with the time of day.")
    shifted.loc[midnight] += pd.Timedelta(days=1)

    if timestamps_adjusted is True:
        dates = original
    elif timestamps_adjusted is False:
        dates = shifted
    elif consecutive(original):
        dates = original
    elif consecutive(shifted):
        dates = shifted
    elif consecutive(original.sort_values()):
        dates = original
    elif consecutive(shifted.sort_values()):
        dates = shifted
    else:
        raise ValueError("Inference rows must be exactly 15 minutes apart.")
    frame["date"] = dates
    frame = frame.sort_values("date").reset_index(drop=True)
    if not consecutive(frame["date"]):
        raise ValueError("Inference rows must be exactly 15 minutes apart, with no duplicates.")
    frame.attrs["timestamps_adjusted"] = True
    return frame


def preprocess_raw_rows(frame: pd.DataFrame, root: Path = ROOT,
                        timestamps_adjusted: bool | None = None) -> np.ndarray:
    """Transform exactly 96 rows with the training feature order and saved scalers."""
    if len(frame) != 96:
        raise ValueError(f"Inference requires exactly 96 raw rows; found {len(frame)}.")
    frame = normalize_inference_rows(frame, timestamps_adjusted)
    target_scaler, other_scaler = _load_scalers(root)
    engineered = engineer_features(frame)
    numeric = engineered[NUMERIC_HISTORY].to_numpy(dtype=np.float64)
    calendar = engineered[CALENDAR_FEATURES].to_numpy(dtype=np.float64)
    numeric_scaled = np.empty_like(numeric, dtype=np.float32)
    numeric_scaled[:, :1] = target_scaler.transform(numeric[:, :1])
    numeric_scaled[:, 1:] = other_scaler.transform(numeric[:, 1:])
    return np.concatenate([numeric_scaled, calendar], axis=1)[None, ...].astype(np.float32)


def resolve_model_paths(root: Path = ROOT, model_path: str | Path | None = None) -> list[Path]:
    """Require all three final seeds for the default ensemble; never silently drop a seed."""
    if model_path is not None:
        paths = [Path(model_path)]
    else:
        paths = []
        for seed in FINAL_SEEDS:
            path = root / "models" / f"final_seed{seed}.keras"
            if not path.is_file():
                path = root / "experiments" / "phase4" / f"final_seed{seed}.keras"
            paths.append(path)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model artifacts: {missing}")
    return paths


def predict_sequence(raw_rows: pd.DataFrame, model_path: str | Path | None = None,
                     root: Path = ROOT, timestamps_adjusted: bool | None = None) -> dict:
    """Serve a nonnegative forecast from the frozen three-seed ensemble by default."""
    import tensorflow as tf

    paths = resolve_model_paths(root, model_path)
    X = preprocess_raw_rows(raw_rows, root, timestamps_adjusted)
    models = [tf.keras.models.load_model(path, compile=False) for path in paths]
    with np.load(root / "outputs" / "scaler_parameters.npz") as scaler:
        mean = float(scaler["target_mean"].item())
        scale = float(scaler["target_scale"].item())
    start = time.perf_counter()
    scaled = [np.asarray(model.predict(X, verbose=0)) for model in models]
    if any(p.shape != (1, 96) or not np.isfinite(p).all() for p in scaled):
        raise RuntimeError("Every model must return 96 finite forecast values.")
    raw_forecast = np.mean(scaled, axis=0).reshape(-1) * scale + mean
    forecast = np.maximum(raw_forecast, 0.0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    disagreement = np.std(np.maximum(np.stack(scaled) * scale + mean, 0), axis=0).reshape(-1) if len(paths) > 1 else None
    return {
        "forecast_kWh": forecast.astype(float).tolist(),
        "ensemble_disagreement_kWh": disagreement.astype(float).tolist() if disagreement is not None else None,
        "peak_kWh": float(forecast.max()),
        "peak_step": int(np.argmax(forecast) + 1),
        "inference_time_ms": elapsed_ms,
        "model": "Final LSTM ensemble (3 seeds)" if len(paths) == 3 else str(paths[0]),
        "model_paths": [str(path) for path in paths],
        "negative_steps_clipped": int(np.sum(raw_forecast < 0)),
        "postprocessing": "Average seed forecasts, inverse-scale to kWh, then floor at zero.",
        "confidence": "Seed disagreement measures variability across the ensemble (when available), not a calibrated prediction interval.",
    }


def predict_frame(frame: pd.DataFrame, model_path: str | Path | None = None,
                  root: Path = ROOT, timestamps_adjusted: bool | None = None) -> dict:
    """Normalize/sort all observations before taking the most recent 96 rows."""
    if len(frame) < 96:
        raise ValueError("CSV must contain at least 96 consecutive observations.")
    frame = normalize_inference_rows(frame, timestamps_adjusted)
    return predict_sequence(frame.tail(96).reset_index(drop=True), model_path=model_path,
                            root=root, timestamps_adjusted=True)


def predict_csv(csv_path, model_path=None, root=ROOT, timestamps_adjusted=None):
    return predict_frame(pd.read_csv(csv_path), model_path, root, timestamps_adjusted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="CSV containing at least 96 raw observations")
    parser.add_argument("--model", default=None, help="Optional final .keras model")
    parser.add_argument("--timestamps", choices=["auto", "uci", "normal"], default="auto", help="Timestamp interpretation")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    result = predict_csv(args.csv, args.model, timestamps_adjusted={"auto": None, "uci": False, "normal": True}[args.timestamps])
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Peak forecast: {result['peak_kWh']:.3f} kWh at step {result['peak_step']}")
        print(f"Inference time: {result['inference_time_ms']:.3f} ms")
        print("Forecast (kWh):")
        print(", ".join(f"{value:.3f}" for value in result["forecast_kWh"]))


if __name__ == "__main__":
    main()
