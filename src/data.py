"""Leakage-aware data preparation for GreenTrade AI 96-to-96 forecasting.

The raw dataset has 11 columns. The model input has 11 engineered channels:
6 historical numeric channels (including past Usage_kWh) and 5 deterministic
calendar channels. Future measured values are never used as inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

TIMESTAMP = "date"
TARGET = "Usage_kWh"
NUMERIC_HISTORY = [
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
]
CALENDAR_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"]
FEATURES = NUMERIC_HISTORY + CALENDAR_FEATURES

@dataclass
class PreparedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list
    target_scaler: StandardScaler
    other_scaler: StandardScaler
    report: dict


def load_and_validate(csv_path: str | Path, expected_rows: int | None = 35040) -> pd.DataFrame:
    """Load, parse and validate raw 15-minute observations; fail loudly on gaps."""
    frame = pd.read_csv(csv_path)
    required = [TIMESTAMP] + NUMERIC_HISTORY[1:] + [TARGET, "NSM", "WeekStatus", "Day_of_week", "Load_Type"]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} rows, found {len(frame):,}.")
    if frame.duplicated().any():
        raise ValueError(f"Found {int(frame.duplicated().sum())} duplicate rows; investigate before proceeding.")

    # UCI source stores dates as day/month/year. dayfirst=True parses that format.
    frame[TIMESTAMP] = pd.to_datetime(frame[TIMESTAMP], dayfirst=True, errors="coerce")
    if frame[TIMESTAMP].isna().any():
        raise ValueError("Unparseable timestamps found.")
    # UCI quirk: readings at 00:00 (NSM == 0) are stamped with the date of the day
    # that is ENDING, so they sit 24 h too early. They belong to the next day.
    midnight = frame["NSM"] == 0
    frame.loc[midnight, TIMESTAMP] = frame.loc[midnight, TIMESTAMP] + pd.Timedelta(days=1)
    frame = frame.sort_values(TIMESTAMP).reset_index(drop=True)
    if frame[TIMESTAMP].duplicated().any():
        raise ValueError("Duplicate timestamps found.")
    missing_cells = int(frame.isna().sum().sum())
    if missing_cells:
        raise ValueError(f"Found {missing_cells} missing cells. Decide/document treatment before training.")
    numeric_cols = NUMERIC_HISTORY
    for col in numeric_cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[numeric_cols].isna().any().any():
        raise ValueError("Non-numeric or missing values found in numeric model columns.")
    intervals = frame[TIMESTAMP].diff().dropna()
    bad_intervals = int((intervals != pd.Timedelta(minutes=15)).sum())
    if bad_intervals:
        raise ValueError(f"Found {bad_intervals} irregular/non-15-minute intervals. Investigate before windowing.")
    frame.attrs["timestamps_adjusted"] = True
    return frame


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create five deterministic calendar inputs; retain historical numeric channels."""
    out = frame.copy()
    seconds = out[TIMESTAMP].dt.hour * 3600 + out[TIMESTAMP].dt.minute * 60 + out[TIMESTAMP].dt.second
    hour_angle = 2 * np.pi * seconds / 86400.0
    dow = out[TIMESTAMP].dt.day_of_week
    dow_angle = 2 * np.pi * dow / 7.0
    out["hour_sin"] = np.sin(hour_angle)
    out["hour_cos"] = np.cos(hour_angle)
    out["dow_sin"] = np.sin(dow_angle)
    out["dow_cos"] = np.cos(dow_angle)
    out["is_weekend"] = (dow >= 5).astype(float)
    return out


def _make_windows(X: np.ndarray, y: np.ndarray, input_len: int, horizon: int, stride: int) -> Tuple[np.ndarray, np.ndarray]:
    n = len(X)
    last_start = n - input_len - horizon
    if last_start < 0:
        return (np.empty((0, input_len, X.shape[1]), dtype=np.float32),
                np.empty((0, horizon), dtype=np.float32))
    starts = range(0, last_start + 1, stride)
    xs, ys = [], []
    for start in starts:
        split = start + input_len
        xs.append(X[start:split])
        ys.append(y[split:split + horizon, 0])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def prepare_data(csv_path: str | Path, input_len: int = 96, horizon: int = 96,
                 train_fraction: float = .70, validation_fraction: float = .15,
                 train_stride: int = 1, evaluation_stride: int = 96,
                 expected_rows: int | None = 35040) -> PreparedData:
    """Chronological split -> train-only scaling -> per-split sequence creation."""
    if not np.isclose(train_fraction + validation_fraction + (1-train_fraction-validation_fraction), 1.0):
        raise ValueError("Invalid split fractions.")
    test_fraction = 1.0 - train_fraction - validation_fraction
    if min(train_fraction, validation_fraction, test_fraction) <= 0:
        raise ValueError("Train/validation/test fractions must all be positive.")
    if input_len <= 0 or horizon <= 0 or train_stride <= 0 or evaluation_stride <= 0:
        raise ValueError("Window lengths and strides must be positive.")

    raw = load_and_validate(csv_path, expected_rows=expected_rows)
    frame = engineer_features(raw)
    n = len(frame)
    train_end = int(n * train_fraction)
    val_end = int(n * (train_fraction + validation_fraction))

    # Fit scalers only on training rows. Past target is scaled using target_scaler.
    numeric = frame[NUMERIC_HISTORY].to_numpy(dtype=np.float64)
    calendar = frame[CALENDAR_FEATURES].to_numpy(dtype=np.float64)
    target = frame[[TARGET]].to_numpy(dtype=np.float64)
    target_scaler = StandardScaler().fit(target[:train_end])
    other_scaler = StandardScaler().fit(numeric[:train_end, 1:])
    numeric_scaled = np.empty_like(numeric, dtype=np.float64)
    numeric_scaled[:, :1] = target_scaler.transform(numeric[:, :1])
    numeric_scaled[:, 1:] = other_scaler.transform(numeric[:, 1:])
    X_all = np.concatenate([numeric_scaled, calendar], axis=1)
    y_all = target_scaler.transform(target)

    bounds = {
        "train": (0, train_end, train_stride),
        "validation": (train_end, val_end, evaluation_stride),
        "test": (val_end, n, evaluation_stride),
    }
    arrays: Dict[str, np.ndarray] = {}
    counts = {}
    for name, (lo, hi, stride) in bounds.items():
        key = "val" if name == "validation" else name
        arrays[f"X_{key}"], arrays[f"y_{key}"] = _make_windows(
            X_all[lo:hi], y_all[lo:hi], input_len, horizon, stride
        )
        counts[name] = {"rows": hi-lo, "sequences": len(arrays[f"X_{key}"]), "stride": stride}

    expected_feature_shape = (input_len, len(FEATURES))
    for split in ("train", "val", "test"):
        X, y = arrays[f"X_{split}"], arrays[f"y_{split}"]
        if X.ndim != 3 or X.shape[1:] != expected_feature_shape:
            raise AssertionError(f"{split} X shape {X.shape} != (samples, {expected_feature_shape})")
        if y.ndim != 2 or y.shape[1] != horizon:
            raise AssertionError(f"{split} y shape {y.shape} != (samples, {horizon})")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise AssertionError(f"Non-finite values in {split} sequences")

    # Audit the scaler fitting scope.
    if not np.allclose(target_scaler.mean_, target[:train_end].mean(axis=0)):
        raise AssertionError("Target scaler was not fitted on training rows only.")
    if not np.allclose(other_scaler.mean_, numeric[:train_end, 1:].mean(axis=0)):
        raise AssertionError("Feature scaler was not fitted on training rows only.")

    report = {
        "dataset_rows": n,
        "raw_columns": len(raw.columns),
        "missing_cells": int(raw.isna().sum().sum()),
        "duplicate_rows": int(raw.duplicated().sum()),
        "duplicate_timestamps": int(raw[TIMESTAMP].duplicated().sum()),
        "date_min": str(raw[TIMESTAMP].min()),
        "date_max": str(raw[TIMESTAMP].max()),
        "interval_minutes": 15,
        "target": TARGET,
        "features": FEATURES,
        "feature_count": len(FEATURES),
        "input_length": input_len,
        "horizon_length": horizon,
        "split_rows": {"train": train_end, "validation": val_end-train_end, "test": n-val_end},
        "splits": counts,
        "shapes": {k: list(v.shape) for k, v in arrays.items()},
        "scalers_fit_on_train_only": True,
        "windows_cross_split_boundaries": False,
        "load_type_in_features": "Load_Type" in FEATURES,
        "target_scaler_mean": float(target_scaler.mean_[0]),
        "target_scaler_scale": float(target_scaler.scale_[0]),
    }
    return PreparedData(**arrays, feature_names=FEATURES.copy(), target_scaler=target_scaler,
                        other_scaler=other_scaler, report=report)


def save_prepared_data(prepared: PreparedData, output_dir: str | Path) -> None:
    """Save arrays, scalers, and a machine-readable preprocessing report."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "prepared_sequences.npz",
        X_train=prepared.X_train, y_train=prepared.y_train,
        X_val=prepared.X_val, y_val=prepared.y_val,
        X_test=prepared.X_test, y_test=prepared.y_test,
    )
    # Persist scaler parameters without pickle for portable review.
    np.savez_compressed(
        output / "scaler_parameters.npz",
        target_mean=prepared.target_scaler.mean_, target_scale=prepared.target_scaler.scale_,
        other_mean=prepared.other_scaler.mean_, other_scale=prepared.other_scaler.scale_,
    )
    (output / "preprocessing_report.json").write_text(
        json.dumps(prepared.report, indent=2), encoding="utf-8"
    )


def build_datasets(cfg: dict, data_dir: str | Path = "data/raw") -> dict:
    """Adapter used by run_baselines / train: config dict -> arrays + scaler stats."""
    f = cfg["forecast"]
    p = prepare_data(
        Path(data_dir) / cfg["data"]["filename"],
        input_len=f["input_length"], horizon=f["horizon_length"],
        train_fraction=f["train_fraction"], validation_fraction=f["validation_fraction"],
        train_stride=f["train_stride"], evaluation_stride=f["evaluation_stride"],
        expected_rows=cfg["data"].get("expected_rows"),
    )
    return {
        "train": (p.X_train, p.y_train), "val": (p.X_val, p.y_val), "test": (p.X_test, p.y_test),
        "feature_names": p.feature_names,
        "target_mean": float(p.target_scaler.mean_[0]),
        "target_std": float(p.target_scaler.scale_[0]),
        "report": p.report,
    }
