"""Portable cross-site 24-hour electricity forecasting.

Only timestamp and historical energy are required. The model accepts one
meter per call. Stored weights are NumPy arrays; no TensorFlow is needed.
Training and testing are in scripts/train_generalization.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/generalization/general_model.npz"
HORIZON = 96
STEP = pd.Timedelta(minutes=15)


def features(past, first_future):
    """Scale each history from its own observed data, never future targets."""
    past = np.asarray(past, dtype=np.float64)
    if past.ndim == 1:
        past = past[None, :]
    if past.shape[1] != 96 or not np.isfinite(past).all() or (past < 0).any():
        raise ValueError("Expected nonnegative finite 96-step history.")
    d = pd.DatetimeIndex(first_future)
    if len(d) != len(past):
        raise ValueError("A future start timestamp is required for each history.")
    # Relative units reduce the difference between a small and a large factory.
    # For a fully idle history no future load can be inferred reliably.
    scale = np.maximum.reduce([past.mean(axis=1), past.max(axis=1) / 4, np.full(len(past), .01)])
    norm = past / scale[:, None]
    h = (d.hour.to_numpy() * 60 + d.minute.to_numpy()) / 1440 * 2 * np.pi
    dow = np.eye(7)[d.dayofweek]
    weekend_next = (d + pd.Timedelta(hours=23, minutes=45)).dayofweek >= 5
    cal = np.column_stack([np.sin(h), np.cos(h), dow, weekend_next])
    return np.column_stack([np.log1p(norm), cal]).astype(np.float32), scale


def model_predict(past, first_future, artifact=MODEL_PATH):
    past = np.asarray(past, dtype=np.float64)
    if past.ndim == 1:
        past = past[None, :]
    X, scale = features(past, first_future)
    with np.load(artifact, allow_pickle=False) as m:
        kind = str(m["kind"].item())
        if kind == "mlp":
            z = np.maximum(X @ m["w0"] + m["b0"], 0)
            z = z @ m["w1"] + m["b1"]
        elif kind == "ridge":
            z = X @ m["w0"] + m["b0"]
        else:
            raise ValueError("Unknown generalization artifact.")
        model = np.expm1(np.clip(z, 0, np.log1p(20))) * scale[:, None]
        blend = float(m["blend"].item())
        pred = blend * model + (1 - blend) * past
    # An inactive meter has no evidence of its future scale; signal this to UI.
    pred[past.max(axis=1) == 0] = 0
    return np.maximum(pred, 0)


def _parse_dates(values, dayfirst):
    # Explicitly preserve year-first timestamps; parse other forms by preference.
    s = values.astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{1,2}-\d{1,2}[ T]")
    dates = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    dates.loc[iso] = pd.to_datetime(s.loc[iso], format="mixed", yearfirst=True, errors="coerce")
    dates.loc[~iso] = pd.to_datetime(s.loc[~iso], format="mixed", dayfirst=dayfirst, errors="coerce")
    if dates.isna().any():
        raise ValueError("Invalid timestamps. Use a consistent local date/time format.")
    return pd.DatetimeIndex(dates)


def prepare_meter(frame, date_col="date", energy_col="Usage_kWh", unit="kWh",
                  timestamp_label="end", dayfirst=True, uci_midnight=False):
    """Return regular 15-minute interval-end energies, original cadence and notes.

    Finer cadences are summed; 30/60-minute energies are divided uniformly
    because the measured intrainterval shape is unavailable. Results will be
    aggregated back to the native cadence for those coarse inputs.
    """
    if date_col not in frame or energy_col not in frame or date_col == energy_col:
        raise ValueError("Choose separate timestamp and electricity columns.")
    if unit not in ("kWh", "kW") or timestamp_label not in ("start", "end"):
        raise ValueError("Choose kWh or kW, and interval start or end timestamps.")
    dates = _parse_dates(frame[date_col], dayfirst)
    if dates.tz is not None:
        raise ValueError("Use timezone-naive local timestamps.")
    if uci_midnight and timestamp_label != "end":
        raise ValueError("Raw UCI timestamps label interval ends.")
    if uci_midnight:
        dates = dates + pd.to_timedelta(((dates.hour == 0) & (dates.minute == 0)).astype(int), unit="D")
    values = pd.to_numeric(frame[energy_col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Consumption must be finite and nonnegative; repair invalid values first.")
    series = pd.Series(values, index=dates).sort_index()
    if len(series) < 2 or series.index.has_duplicates:
        raise ValueError("Meter timestamps must be unique.")
    delta = series.index.to_series().diff().dropna()
    minutes = delta.iloc[0].total_seconds() / 60
    if not (delta == delta.iloc[0]).all():
        raise ValueError("Missing/irregular intervals: provide an uninterrupted sequence.")
    if minutes not in (1, 3, 5, 15, 30, 60):
        raise ValueError("Supported native intervals: 1, 3, 5, 15, 30 or 60 minutes.")
    dt = pd.Timedelta(minutes=minutes)
    if unit == "kW":
        series = series * (minutes / 60)
    if timestamp_label == "start":
        series.index = series.index + dt
    notes = []
    if minutes < 15:
        # Transform interval-end data into complete aligned 15-minute sums.
        grp = series.groupby(series.index.ceil("15min"))
        counts = grp.size()
        series = grp.sum()[counts == 15 // minutes]
        notes.append("Finer readings summed into complete 15-minute energy intervals.")
    elif minutes > 15:
        n = int(minutes // 15)
        grid = pd.date_range(series.index[0] - dt + STEP, periods=len(series) * n, freq=STEP)
        series = pd.Series(np.repeat(series.to_numpy() / n, n), index=grid)
        notes.append("Coarse history was uniformly apportioned; forecasts are returned at the measured cadence. Within-interval peaks are not observed.")
    if len(series) < 96 or not (series.index.to_series().diff().dropna() == STEP).all():
        raise ValueError("Provide at least 24 hours of complete aligned meter history.")
    if not (series.index == series.index.floor("15min")).all():
        raise ValueError("Meter intervals must align to the 15-minute grid; check the timestamp convention.")
    return series, int(minutes), notes


def predict_general(frame, date_col="date", energy_col="Usage_kWh", unit="kWh",
                    timestamp_label="end", dayfirst=True, uci_midnight=False, artifact=MODEL_PATH):
    series, minutes, notes = prepare_meter(frame, date_col, energy_col, unit, timestamp_label,
                                         dayfirst, uci_midnight)
    last = series.iloc[-96:]
    first = last.index[-1] + STEP
    future = model_predict(last.to_numpy(), [first], artifact)[0]
    end = pd.date_range(first, periods=96, freq=STEP)
    if minutes > 15:
        n = minutes // 15
        future = future.reshape(-1, n).sum(axis=1)
        end = end[n-1::n]
    if minutes < 15:
        notes.append("Prediction resolution remains 15 minutes; finer forecast values are not inferred.")
    step = max(minutes, 15)
    times = end - pd.Timedelta(minutes=step) if timestamp_label == "start" else end
    if not last.max():
        notes.append("All of the latest 24 hours were zero; the forecast is zero and future startup is unknown.")
    if minutes != 15:
        notes.append("The learned model was evaluated at 15-minute resolution; other cadences are converted, not independently trained.")
    return {"timestamps": times, "forecast_kWh": future, "interval_minutes": step,
            "total_kWh": float(future.sum()), "peak_average_kW": float(future.max() * 60 / step),
            "rows_read": len(frame), "notes": notes,
            "model": "Shared cross-company load-history model (holdout-validated)"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True)
    p.add_argument("--date-col", default="date")
    p.add_argument("--energy-col", default="Usage_kWh")
    p.add_argument("--unit", choices=("kWh", "kW"), default="kWh")
    p.add_argument("--timestamp-label", choices=("start", "end"), default="end")
    p.add_argument("--monthfirst", action="store_true")
    p.add_argument("--uci-midnight", action="store_true")
    p.add_argument("--output")
    args = p.parse_args()
    r = predict_general(pd.read_csv(args.csv), args.date_col, args.energy_col, args.unit,
                        args.timestamp_label, not args.monthfirst, args.uci_midnight)
    out = pd.DataFrame({"date": r["timestamps"], "forecast_kWh": r["forecast_kWh"]})
    if args.output:
        out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(json.dumps({k:v for k,v in r.items() if k not in ("timestamps","forecast_kWh")}, indent=2))


if __name__ == "__main__":
    main()
