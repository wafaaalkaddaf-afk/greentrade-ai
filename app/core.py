"""GreenTrade dashboard logic using the frozen three-seed ensemble.

The dashboard uses packaged test windows, training scaler parameters, and
saved weights. Business calculations are illustrative scenarios, not actual
bills, production guarantees or compliance estimates. No Streamlit dependency.
"""


from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SEQUENCES_PATH = REPO_ROOT / "outputs" / "prepared_sequences.npz"
SCALERS_PATH = REPO_ROOT / "outputs" / "scaler_parameters.npz"
REPORT_PATH = REPO_ROOT / "outputs" / "preprocessing_report.json"
MODEL_DIR = REPO_ROOT / "experiments" / "phase4"
PHASE3_LOG = REPO_ROOT / "experiments" / "phase3_experiment_log.csv"
BASELINE_LOG = REPO_ROOT / "experiments" / "baseline_results_reproduced.csv"

from src.data import NUMERIC_HISTORY
from src.predict import normalize_inference_rows, preprocess_raw_rows

SEED = 42
SEEDS = (42, 43, 44)
INPUT_STEPS = 96          # 24 hours of 15-minute readings in
HORIZON = 96              # 24 hours of 15-minute forecasts out
INTERVAL_MINUTES = 15
CAPACITY_KWH = INTERVAL_MINUTES / 60.0   # one interval of 1 kW is 0.25 kWh

# The CO2 column is channel 3 of the 11 input channels; channels 1-5 are scaled
# with other_mean / other_scale, so channel 3 is index 2 of those arrays.
CO2_CHANNEL = 3
CO2_OTHER_INDEX = 2


# --------------------------------------------------------------------------- #
# Tariff
# --------------------------------------------------------------------------- #
# KEPCO industrial (B), high voltage A, option II: the energy charge
# (전력량요금) in KRW per kWh, three time-of-use bands, by season.
#
# Source: https://biz-energy.org/columns/tou-load-periods (OpenEnergy, 1 Sep 2026),
#         reporting KEPCO 기본공급약관 별표1 (monthly tariff table) and 별표3
#         (season and time-of-use table) as in force from 2026-07-01.
# Cross-check: https://tsec.kr/blog/insight/factory-solar-bill-savings-calc/
#         (13 Nov 2026), same three-band table.
#
# Scope: the energy charge only. A real bill also carries the base charge on
# billing demand, the climate/environment charge, the fuel-cost adjustment, the
# 3.7% industry fund and 10% VAT, so the cost shown is below a real bill.
TARIFF_KRW_PER_KWH = {
    "summer": {"off": 116.0, "mid": 163.8, "peak": 229.0},        # Jun - Aug
    "spring_fall": {"off": 116.0, "mid": 133.4, "peak": 150.9},   # Mar - May, Sep - Oct
    "winter": {"off": 123.0, "mid": 164.0, "peak": 204.6},        # Nov - Feb
}

# Off-peak is 22:00-08:00 in every season; every hour outside these peak ranges
# is mid-peak. Winter differs from the other two seasons.
PEAK_HOURS = {
    "summer": [(15, 21)],
    "spring_fall": [(15, 21)],
    "winter": [(9, 12), (16, 19)],
}
MID_HOURS = {
    "summer": [(8, 15), (21, 22)],
    "spring_fall": [(8, 15), (21, 22)],
    "winter": [(8, 9), (12, 16), (19, 22)],
}

# A plant manager with one contracted all-in price can put it here instead.
PRICE_OVERRIDE_KRW_PER_KWH = None

TARIFF_SOURCES = (
    "KEPCO industrial (B) high-voltage A option II energy charge, "
    "https://biz-energy.org/columns/tou-load-periods (OpenEnergy, 1 Sep 2026), "
    "cross-checked against https://tsec.kr/blog/insight/factory-solar-bill-savings-calc/ (13 Nov 2026)"
)


def season_of(stamp) -> str:
    """KEPCO season of a timestamp: the season follows the calendar month."""
    month = stamp.month
    if 6 <= month <= 8:
        return "summer"
    if month in (3, 4, 5, 9, 10):
        return "spring_fall"
    return "winter"


def tou_band(stamp) -> str:
    """off / mid / peak for one timestamp.

    Sunday is off-peak all day, Saturday's peak hours are charged as mid-peak,
    and public holidays (not modelled here) would also be off-peak.
    """
    if stamp.weekday() == 6:
        return "off"
    if stamp.hour >= 22 or stamp.hour < 8:
        return "off"
    if stamp.weekday() == 5:
        return "mid"
    for start, end in PEAK_HOURS[season_of(stamp)]:
        if start <= stamp.hour < end:
            return "peak"
    return "mid"


def price_for(stamp) -> float:
    """KRW per kWh for one timestamp."""
    if PRICE_OVERRIDE_KRW_PER_KWH is not None:
        return float(PRICE_OVERRIDE_KRW_PER_KWH)
    return TARIFF_KRW_PER_KWH[season_of(stamp)][tou_band(stamp)]


def band_hours(stamp) -> dict[str, list[int]]:
    """Clock hours of each band on the calendar day of `stamp`."""
    midnight = pd.Timestamp(stamp).normalize()
    out = {"off": [], "mid": [], "peak": []}
    for hour in range(24):
        out[tou_band(midnight + pd.Timedelta(hours=hour))].append(hour)
    return out


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #
def load_sequences() -> dict:
    """The prepared sequences and the scaler parameters, in original units."""
    sequences = np.load(SEQUENCES_PATH)
    scalers = np.load(SCALERS_PATH)
    target_mean = float(scalers["target_mean"][0])
    target_scale = float(scalers["target_scale"][0])
    out = {
        "target_mean": target_mean,
        "target_scale": target_scale,
        "other_mean": scalers["other_mean"],
        "other_scale": scalers["other_scale"],
    }
    for split in ("train", "val", "test"):
        out[f"X_{split}"] = sequences[f"X_{split}"]
        out[f"y_{split}"] = sequences[f"y_{split}"]
    # y_* are scaled; keep an unscaled copy because every displayed number is in kWh.
    out["y_train_kwh"] = out["y_train"] * target_scale + target_mean
    out["y_test_kwh"] = out["y_test"] * target_scale + target_mean
    return out


def load_forecaster(seed: int = SEED):
    """Load one frozen seed, with a compatible-weights fallback."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras

    path = MODEL_DIR / f"final_seed{seed}.keras"
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        return keras.models.load_model(path, compile=False)
    except Exception:
        with tempfile.TemporaryDirectory(prefix=f"greentrade_seed{seed}_") as folder:
            with zipfile.ZipFile(path) as archive:
                archive.extract("model.weights.h5", folder)
            model = keras.Sequential([
                keras.layers.Input(shape=(INPUT_STEPS, 11), name="input_window"),
                keras.layers.LSTM(128, name="recurrent_layer"),
                keras.layers.Dropout(0.2, name="dropout"),
                keras.layers.Dense(HORIZON, name="forecast_output"),
            ], name="GreenTrade_lstm")
            model.load_weights(os.path.join(folder, "model.weights.h5"))
            return model


def load_ensemble():
    return {seed: load_forecaster(seed) for seed in SEEDS}


def forecasts_by_seed(models, X, target_mean, target_scale):
    """Return all three original kWh predictions, before clipping."""
    if set(models) != set(SEEDS):
        raise ValueError("All three frozen seeds (42, 43, 44) are required.")
    out = {}
    for seed in SEEDS:
        pred = np.asarray(models[seed].predict(X, verbose=0))
        if pred.shape != (len(X), HORIZON) or not np.isfinite(pred).all():
            raise ValueError(f"Seed {seed} must return {HORIZON} finite values per window.")
        out[seed] = pred * target_scale + target_mean
    return out


def forecast_kwh(models, X, target_mean, target_scale):
    """Average all original forecasts, then floor at zero (serving rule)."""
    raw = np.mean(list(forecasts_by_seed(models, X, target_mean, target_scale).values()), axis=0)
    return np.maximum(raw, 0.0)


def window_start_times(count: int, report: dict | None = None) -> list[pd.Timestamp]:
    """First timestamp of each test window.

    The input window and the forecast window follow each other, and the test
    split is evaluated with stride 96, so window i starts 96 steps after the
    previous one.
    """
    report = report or json.loads(REPORT_PATH.read_text())
    test_start_row = report["split_rows"]["train"] + report["split_rows"]["validation"]
    first_step = pd.Timestamp(report["date_min"])
    return [
        first_step + pd.Timedelta(minutes=INTERVAL_MINUTES * (test_start_row + HORIZON * i + HORIZON))
        for i in range(count)
    ]


def day_stamps(start: pd.Timestamp) -> pd.DatetimeIndex:
    """The 96 timestamps of one forecast day."""
    return pd.date_range(start, periods=HORIZON, freq=f"{INTERVAL_MINUTES}min")


def build_forecast_bundle(models, data: dict) -> dict:
    """Forecast every test window, date it, and choose the demo day."""
    predictions = forecasts_by_seed(models, data["X_test"], data["target_mean"], data["target_scale"])
    raw = np.mean(list(predictions.values()), axis=0)
    forecast = np.maximum(raw, 0.0)
    actual = data["y_test_kwh"]
    error = np.abs(forecast - actual)
    starts = window_start_times(len(forecast))
    per_window_mae = error.mean(axis=1)

    # The demo day is the weekday with the median error of the test weekdays: not
    # the best day and not the worst, and a weekday because KEPCO weekend tariffs
    # differ (Sunday is off-peak all day).
    weekdays = [i for i, s in enumerate(starts) if s.weekday() < 5]
    weekdays = weekdays or list(range(len(starts)))
    demo_index = sorted(weekdays, key=lambda i: per_window_mae[i])[len(weekdays) // 2]

    return {
        "forecast": forecast,
        "raw_mae": float(np.abs(raw - actual).mean()),
        "negative_steps_clipped": int((raw < 0).sum()),
        "seed_metrics": seed_metrics(predictions, actual),
        "actual": actual,
        "error": error,
        "mae": float(error.mean()),
        "rmse": float(np.sqrt(((forecast - actual) ** 2).mean())),
        "per_window_mae": per_window_mae,
        "window_starts": starts,
        "demo_index": demo_index,
        "demo_stamps": day_stamps(starts[demo_index]),
    }


def seed_metrics(predictions, actual):
    per_seed = {seed: float(np.abs(p - actual).mean()) for seed, p in predictions.items()}
    values = np.array(list(per_seed.values()))
    return {"per_seed": per_seed, "mean": float(values.mean()), "std": float(values.std(ddof=1))}


def three_seed_test_mae(model_loader=load_forecaster, data: dict | None = None) -> dict:
    """Original seed metrics, without the deployment floor."""
    data = data or load_sequences()
    models = {seed: model_loader(seed) for seed in SEEDS}
    predictions = forecasts_by_seed(models, data["X_test"], data["target_mean"], data["target_scale"])
    return seed_metrics(predictions, data["y_test_kwh"])


def emission_factor(data: dict | None = None) -> dict:
    """Compute the dataset ratio on identical unique training-input timestamps.

    The windows have stride 1; keep the first window and the final observation
    from each successive window. The last 96 target-only rows lack matched CO2
    in the inputs, so are excluded from both sums.
    """
    data = data or load_sequences()
    X = data["X_train"]
    unique = np.concatenate([X[0], X[1:, -1, :]], axis=0)
    co2_t = unique[:, CO2_CHANNEL].astype(float) * data["other_scale"][CO2_OTHER_INDEX] + data["other_mean"][CO2_OTHER_INDEX]
    kwh = unique[:, 0].astype(float) * data["target_scale"] + data["target_mean"]
    total_tco2 = float(co2_t.sum())
    total_kwh = float(kwh.sum())
    if total_kwh <= 0 or not np.isfinite([total_kwh, total_tco2]).all() or total_tco2 < 0:
        raise ValueError("Invalid aggregate training meter values.")
    return {"kg_per_kwh": total_tco2 * 1000.0 / total_kwh, "total_tco2": total_tco2,
            "total_kwh": total_kwh, "unique_rows": len(unique)}


# --------------------------------------------------------------------------- #
# The daily business layer
# --------------------------------------------------------------------------- #
def as_profile(values, stamps) -> pd.Series:
    """A forecast day as a time-indexed series of kWh per 15 minutes."""
    a = np.asarray(values, dtype=float)
    index = pd.DatetimeIndex(stamps)
    if a.shape != (HORIZON,) or len(index) != HORIZON or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Expected 96 finite nonnegative kWh readings.")
    if index.hasnans or not (index[1:] - index[:-1] == pd.Timedelta(minutes=15)).all():
        raise ValueError("Expected 96 consecutive timestamps spaced 15 minutes apart.")
    return pd.Series(a, index=index)


def daily_business_layer(values, stamps, ef_kg_per_kwh: float) -> dict:
    """One forecast day -> energy, cost, CO2, peak hour and peak 15-minute demand."""
    profile = as_profile(values, stamps)
    prices = np.array([price_for(stamp) for stamp in profile.index])
    hourly = profile.groupby(profile.index.hour).sum()
    cost = float((profile.values * prices).sum())
    total = float(profile.sum())
    return {
        "total_kwh": total,
        "cost_krw": cost,
        "kg_co2": total * ef_kg_per_kwh,
        "peak_hour": int(hourly.idxmax()),
        "trough_hour": int(hourly.idxmin()),
        "peak_hour_kwh": float(hourly.max()),
        "trough_hour_kwh": float(hourly.min()),
        # 15-minute kWh x 4 = the average kW over that interval, the demand figure
        # the plant's billing demand is set from.
        "peak_kw": float(profile.max() / CAPACITY_KWH),
        "mean_price_krw": cost / total if total else 0.0,
        "hourly": hourly,
        "prices": prices,
    }


def _spread_evenly(values: np.ndarray, positions: np.ndarray, energy: float, cap: float):
    """Add `energy` over `positions`, evenly, never taking an interval above `cap`.

    Water-filling: everyone with room takes an equal share until the energy is
    placed or every interval sits at the cap. Returns the values and the energy
    that did not fit.
    """
    values = values.copy()
    room = np.maximum(cap - values[positions], 0.0)
    remaining = float(energy)
    while remaining > 1e-9 and (room > 1e-9).any():
        open_slots = room > 1e-9
        share = remaining / open_slots.sum()
        take = np.where(open_slots, np.minimum(room, share), 0.0)
        values[positions] += take
        room -= take
        remaining -= float(take.sum())
    return values, max(remaining, 0.0)


def _fill_to_cap(values: np.ndarray, positions: np.ndarray, energy: float, cap: float):
    """Add `energy` over `positions`, filling the emptiest intervals up to `cap` first."""
    values = values.copy()
    room = cap - values[positions]
    order = np.argsort(-room, kind="stable")
    remaining = float(energy)
    for j in order:
        if remaining <= 1e-9:
            break
        take = min(max(float(room[j]), 0.0), remaining)
        values[positions[j]] += take
        remaining -= take
    return values, max(remaining, 0.0)


def shift_load(values, stamps, share: float, mode: str = "spread", hour_only: int | None = None):
    """Move part of the peak-tariff load into the off-peak intervals.

    `share` is the fraction of the movable (peak-band) energy that moves. The
    daily energy is unchanged: whatever leaves the peak intervals is added to
    the off-peak ones. Nothing is pushed above the day's original peak interval,
    so the scenario never creates a new demand maximum.

    `mode="spread"` adds the moved energy evenly across the off-peak intervals;
    `mode="concentrated"` fills the off-peak intervals with the most room first.
    `hour_only` restricts the move to a single clock hour (the busiest one).
    """
    profile = as_profile(values, stamps)
    if not np.isfinite(share) or not 0 <= share <= 1 or mode not in ("spread", "concentrated"):
        raise ValueError("Share must be between 0 and 1; choose spread or concentrated.")
    bands = np.array([tou_band(stamp) for stamp in profile.index])
    peak_positions = np.where(bands == "peak")[0]
    off_positions = np.where(bands == "off")[0]
    original = profile.values.astype(float)
    cap = float(original.max())

    source = peak_positions
    if hour_only is not None:
        hours = profile.index.hour.to_numpy()
        source = peak_positions[hours[peak_positions] == hour_only]

    movable = float(original[source].sum())
    moved = movable * float(share)
    shifted = original.copy()
    if share >= 1.0:
        shifted[source] = 0.0
    else:
        shifted[source] = original[source] * (1.0 - float(share))

    if mode == "concentrated":
        shifted, unplaced = _fill_to_cap(shifted, off_positions, moved, cap)
    else:
        shifted, unplaced = _spread_evenly(shifted, off_positions, moved, cap)

    if unplaced > 1e-9:
        # Not all of it fits under the cap: put the rest back where it came from,
        # in proportion, so the daily energy stays exactly constant.
        share_of_source = original[source] / original[source].sum()
        shifted[source] += unplaced * share_of_source

    return {
        "values": shifted,
        "moved_kwh": moved - unplaced,
        "unplaced_kwh": unplaced,
        "movable_kwh": movable,
        "cap_kwh": cap,
        "peak_positions": peak_positions,
        "off_positions": off_positions,
    }


SCENARIOS = (
    # (label, share, mode, hour_only)
    ("1. No shift (baseline)", 0.0, "spread", None),
    ("2. Busiest peak hour only", 1.0, "spread", "busiest"),
    ("3. 25% of the movable load, spread", 0.25, "spread", None),
    ("4. 50% of the movable load, spread", 0.50, "spread", None),
    ("5. 100% of the movable load, spread (ceiling)", 1.0, "spread", None),
    ("6. 50% of the movable load, concentrated", 0.50, "concentrated", None),
)


def _busiest_peak_hour(profile: pd.Series) -> int | None:
    """The peak-band hour with the most energy in it."""
    hourly = profile.groupby(profile.index.hour).sum()
    peak_hours = [h for h in hourly.index if tou_band(profile.index[profile.index.hour == h][0]) == "peak"]
    return int(max(peak_hours, key=lambda h: hourly[h])) if peak_hours else None


def scenario_table(values, stamps, ef_kg_per_kwh: float, share: float | None = None,
                   mode: str = "spread") -> tuple[pd.DataFrame, dict]:
    """The six designed scenarios, plus the row for a custom share.

    Two rules are checked on every row and the table refuses to be built if one
    fails: the daily energy is unchanged, and no row exceeds the day's original
    peak 15-minute demand.
    """
    profile = as_profile(values, stamps)
    base = daily_business_layer(profile.values, stamps, ef_kg_per_kwh)
    original_peak_kw = base["peak_kw"]
    busiest = _busiest_peak_hour(profile)

    rows = []
    extras = {}
    for label, sc_share, sc_mode, hour_flag in SCENARIOS:
        hour_only = busiest if hour_flag == "busiest" else None
        result = shift_load(profile.values, stamps, sc_share, sc_mode, hour_only)
        after = daily_business_layer(result["values"], stamps, ef_kg_per_kwh)
        rows.append(
            {
                "Scenario": label,
                "Moved (kWh)": result["moved_kwh"],
                "Cost (KRW)": after["cost_krw"],
                "Saving (KRW)": base["cost_krw"] - after["cost_krw"],
                "Saving (%)": 100.0 * (base["cost_krw"] - after["cost_krw"]) / base["cost_krw"] if base["cost_krw"] else 0.0,
                "CO2 (kg)": after["kg_co2"],
                "Peak (kW)": after["peak_kw"],
                "Peak OK?": "yes" if after["peak_kw"] <= original_peak_kw + 1e-6 else "NO",
                "Daily energy (kWh)": after["total_kwh"],
            }
        )
        extras[label] = result

    if share is not None:
        result = shift_load(profile.values, stamps, share, mode)
        after = daily_business_layer(result["values"], stamps, ef_kg_per_kwh)
        label = f"Your choice: {share:.0%} of the movable load, {'spread' if mode == 'spread' else 'concentrated'}"
        rows.append(
            {
                "Scenario": label,
                "Moved (kWh)": result["moved_kwh"],
                "Cost (KRW)": after["cost_krw"],
                "Saving (KRW)": base["cost_krw"] - after["cost_krw"],
                "Saving (%)": 100.0 * (base["cost_krw"] - after["cost_krw"]) / base["cost_krw"] if base["cost_krw"] else 0.0,
                "CO2 (kg)": after["kg_co2"],
                "Peak (kW)": after["peak_kw"],
                "Peak OK?": "yes" if after["peak_kw"] <= original_peak_kw + 1e-6 else "NO",
                "Daily energy (kWh)": after["total_kwh"],
            }
        )
        extras[label] = result

    table = pd.DataFrame(rows)

    # The two rules, checked in code so a bad row cannot be displayed quietly.
    energy_drift = (table["Daily energy (kWh)"] - base["total_kwh"]).abs().max()
    if energy_drift > 1e-6:
        raise AssertionError(f"a scenario changed the daily energy by {energy_drift:.6f} kWh")
    worst_peak = table["Peak (kW)"].max()
    if worst_peak > original_peak_kw + 1e-6:
        raise AssertionError(f"a scenario reached {worst_peak:.3f} kW, above the original {original_peak_kw:.3f} kW")

    context = {
        "base": base,
        "extras": extras,
        "busiest_peak_hour": busiest,
        "original_peak_kw": original_peak_kw,
        "movable_kwh": float(profile.values[np.array([tou_band(s) for s in profile.index]) == "peak"].sum()),
        "cap_kwh": float(profile.max()),
    }
    return table, context


# --------------------------------------------------------------------------- #
# Model comparison
# --------------------------------------------------------------------------- #
RECURRENT_MODELS = ("lstm", "simplernn", "gru")


def comparison_table() -> pd.DataFrame:
    """Saved-artifact validation metrics for three recurrent models and three baselines.

    Both files are read as they are: same 96-in/96-out windows, same 11 features,
    same chronological 70/15/15 split, 53 non-overlapping validation windows.
    The numbers are the ones stored in the files, not recomputed.
    """
    phase3 = pd.read_csv(PHASE3_LOG)
    # One row per recurrent model: its Adam run, which is the run the phase-3
    # comparison was made on (seed 42, 64 units, dropout 0.2, lr 0.001).
    recurrent = phase3[(phase3["model"].isin(RECURRENT_MODELS)) & (phase3["optimizer"] == "adam")]
    if "artifact_status" in recurrent.columns:
        recurrent = recurrent[recurrent["artifact_status"] == "matches_saved_artifact"]
    recurrent = recurrent.drop_duplicates(subset="model", keep="last")
    recurrent_rows = pd.DataFrame(
        {
            "Model": [f"{m.upper() if m != 'simplernn' else 'SimpleRNN'} (phase 3)" for m in recurrent["model"]],
            "Source": recurrent["experiment_id"].to_numpy(),
            "MAE (kWh)": recurrent["val_mae_kwh"].to_numpy(),
            "RMSE (kWh)": recurrent["val_rmse_kwh"].to_numpy(),
            "R2": recurrent["val_r2"].to_numpy(),
        }
    )
    baselines = pd.read_csv(BASELINE_LOG)
    baseline_rows = pd.DataFrame(
        {
            "Model": baselines["model"].to_numpy(),
            "Source": "experiments/baseline_results_reproduced.csv",
            "MAE (kWh)": baselines["MAE_kWh"].to_numpy(),
            "RMSE (kWh)": baselines["RMSE_kWh"].to_numpy(),
            "R2": baselines["R2"].to_numpy(),
        }
    )
    return pd.concat([recurrent_rows, baseline_rows], ignore_index=True)


# --------------------------------------------------------------------------- #
# Uploaded consumption file
# --------------------------------------------------------------------------- #
# The model only needs the six historical numeric channels and the timestamp.
REQUIRED_COLUMNS = ("date", *NUMERIC_HISTORY)


def missing_columns(frame: pd.DataFrame) -> list[str]:
    present = set(frame.columns)
    return [c for c in REQUIRED_COLUMNS if c not in present]


def forecast_uploaded_csv(raw: bytes, models, timestamp_mode: str = "auto") -> dict:
    """Forecast the next 96 readings from the latest 96 consecutive observations.

    Use the training scalers, never fit a scaler or evaluate on the uploaded CSV.
    """
    modes = {"auto": None, "uci": False, "normal": True}
    if timestamp_mode not in modes:
        raise ValueError("Unknown timestamp mode.")
    frame = pd.read_csv(io.BytesIO(raw))
    if len(frame) < INPUT_STEPS:
        raise ValueError("At least 96 consecutive readings are required.")
    frame = normalize_inference_rows(frame, modes[timestamp_mode])
    input_rows = frame.tail(INPUT_STEPS).reset_index(drop=True)
    X = preprocess_raw_rows(input_rows, REPO_ROOT, timestamps_adjusted=True)
    with np.load(SCALERS_PATH) as scalers:
        mean = float(scalers["target_mean"].item())
        scale = float(scalers["target_scale"].item())
    predictions = forecasts_by_seed(models, X, mean, scale)
    raw_forecast = np.mean(list(predictions.values()), axis=0)[0]
    return {
        "forecast": np.maximum(raw_forecast, 0),
        "stamps": day_stamps(frame["date"].iloc[-1] + pd.Timedelta(minutes=INTERVAL_MINUTES)),
        "rows_read": len(frame),
        "negative_steps_clipped": int((raw_forecast < 0).sum()),
    }


# --------------------------------------------------------------------------- #
# Renewable energy scenario (a what-if, not a measurement)
# --------------------------------------------------------------------------- #
# Every number below is an assumption the user can move. The two constants that
# shape the solar curve are assumptions too, and they are printed on the screen.
SUN_UP_HOUR = 7.0        # assumption: the sun is above the horizon from 07:00
SUN_DOWN_HOUR = 18.0     # assumption: and sets at 18:00
SOLAR_PEAK_HOUR = 12.5   # assumption: the curve peaks at 12:30

PV_DEFAULTS = {
    "capacity_kwp": 200.0,      # assumption, not a measurement
    "capacity_factor": 0.15,    # assumption: 15% of 24 h at full output, a mid-latitude figure
    "self_consume_share": 0.80, # assumption: share of generation the plant can use itself
}


def solar_shape(stamps) -> np.ndarray:
    """A plain half-sine day, normalised so the 96 values sum to 1.

    Shape only: the daily energy comes from the capacity and the capacity
    factor. Zero outside 07:00-18:00, peaking at 12:30.
    """
    hours = np.array([(stamp.hour * 60 + stamp.minute) / 60.0 for stamp in stamps])
    shape = np.zeros_like(hours)
    inside = (hours >= SUN_UP_HOUR) & (hours <= SUN_DOWN_HOUR)
    span = SUN_DOWN_HOUR - SUN_UP_HOUR
    shape[inside] = np.sin(np.pi * (hours[inside] - SUN_UP_HOUR) / span)
    total = shape.sum()
    return shape / total if total > 0 else shape


def renewable_scenario(values, stamps, ef_kg_per_kwh: float, capacity_kwp: float,
                       capacity_factor: float, self_consume_share: float) -> dict:
    """What a PV array of this size would do to this forecast day, under stated assumptions."""
    profile = as_profile(values, stamps)
    load = profile.values.astype(float)
    prices = np.array([price_for(stamp) for stamp in profile.index])

    shape = solar_shape(profile.index)
    if not np.isfinite([capacity_kwp, capacity_factor, self_consume_share]).all() or capacity_kwp < 0 or not 0 <= capacity_factor <= 1 or not 0 <= self_consume_share <= 1:
        raise ValueError("Invalid PV inputs.")
    requested_generation = shape * capacity_kwp * 24.0 * capacity_factor
    generation = np.minimum(requested_generation, capacity_kwp * CAPACITY_KWH)
    wanted = generation * self_consume_share
    offset = np.minimum(wanted, load)                               # cannot use more than the plant uses
    self_consumed = float(offset.sum())
    gen_total = float(generation.sum())
    return {
        "generation_kwh": gen_total,
        "nameplate_limited": bool(np.any(requested_generation > generation + 1e-9)),
        "peak_generation_kw": float(generation.max() / CAPACITY_KWH),
        "self_consumed_kwh": self_consumed,
        "exported_kwh": gen_total - self_consumed,
        "coverage": self_consumed / float(load.sum()) if load.sum() else 0.0,
        "kg_co2_avoided": self_consumed * ef_kg_per_kwh,
        "krw_saved": float((offset * prices).sum()),
        "load_capped": self_consumed < float(wanted.sum()) - 1e-9,
        "profile": generation,
        "offset": offset,
    }


# --------------------------------------------------------------------------- #
# CBAM indicative estimate (electricity component only)
# --------------------------------------------------------------------------- #
CBAM_DEFAULTS = {
    "annual_output_t": 100_000.0,     # assumption: tonnes of steel per year
    "mwh_per_tonne": 0.5,             # assumption: electricity per tonne of steel
    "ets_price_eur": 80.0,            # assumption: EUR per tCO2; not a live quote
}


def cbam_estimate(annual_output_t: float, mwh_per_tonne: float, ets_price_eur: float,
                  ef_kg_per_kwh: float) -> dict:
    """Electricity-related emissions and what they would cost at a certificate price.

    Deliberately narrow: electricity only. Process emissions, precursors and free
    allocation are not modelled, so this is not a CBAM obligation.
    """
    if not np.isfinite([annual_output_t, mwh_per_tonne, ets_price_eur, ef_kg_per_kwh]).all() or min(annual_output_t, mwh_per_tonne, ets_price_eur, ef_kg_per_kwh) < 0:
        raise ValueError("Carbon scenario inputs must be finite and nonnegative.")
    kwh_per_tonne = mwh_per_tonne * 1000.0
    tco2_per_tonne = kwh_per_tonne * ef_kg_per_kwh / 1000.0
    total_tco2 = tco2_per_tonne * annual_output_t
    return {
        "kwh_per_tonne": kwh_per_tonne,
        "tco2_per_tonne": tco2_per_tonne,
        "total_tco2": total_tco2,
        "total_eur": total_tco2 * ets_price_eur,
        "eur_per_tonne": tco2_per_tonne * ets_price_eur,
        "total_mwh": annual_output_t * mwh_per_tonne,
        "ef_kg_per_kwh": ef_kg_per_kwh,
    }


# --------------------------------------------------------------------------- #
# Report text
# --------------------------------------------------------------------------- #
def _report_table_text(table: pd.DataFrame) -> str:
    """The scenario table as fixed-width lines that fit a text file."""
    head = (f"{'Scenario':<34}{'Moved':>8}{'Cost':>11}{'Saving':>9}"
            f"{'Save %':>7}{'CO2 kg':>9}{'Peak kW':>8}{'OK':>4}")
    lines = [head, "-" * len(head)]
    for _, row in table.iterrows():
        label = (str(row["Scenario"]).replace(" of the movable load", "")
                 .replace("Your choice: ", "Yours: "))[:33]
        lines.append(
            f"{label:<34}{row['Moved (kWh)']:>8,.0f}{row['Cost (KRW)']:>11,.0f}"
            f"{row['Saving (KRW)']:>9,.0f}{row['Saving (%)']:>7.1f}{row['CO2 (kg)']:>9,.1f}"
            f"{row['Peak (kW)']:>8,.1f}{str(row['Peak OK?']):>4}"
        )
    lines.append("")
    lines.append(f"Daily energy {table['Daily energy (kWh)'].iloc[0]:,.1f} kWh in every row.")
    return "\n".join(lines)


def build_report_text(bundle: dict, ef: dict, table: pd.DataFrame, share: float, mode: str,
                      renewable: dict | None = None, cbam: dict | None = None) -> str:
    """The plain-text summary a plant manager can download.

    `renewable` and `cbam` carry the inputs and results of the two calculator
    screens, so nothing leaves the app without its assumptions attached.
    """
    index = bundle["demo_index"]
    stamps = bundle["demo_stamps"]
    day = daily_business_layer(bundle["forecast"][index], stamps, ef["kg_per_kwh"])
    table_text = _report_table_text(table)
    lines = [
        "GreenTrade AI - daily summary",
        "=" * 60,
        "",
        f"Demo day: {stamps[0]:%A %d %B %Y}, {stamps[0]:%H:%M} to {stamps[-1] + pd.Timedelta(minutes=INTERVAL_MINUTES):%H:%M}",
        "Source: 24-hour forecast of the three-seed LSTM ensemble over the test split,",
        "        experiments/phase4/final_seed{42,43,44}.keras",
        "",
        "The day at a glance",
        "-" * 60,
        f"Energy                 : {day['total_kwh']:,.1f} kWh",
        f"Electricity cost       : {day['cost_krw']:,.0f} KRW (energy charge only)",
        f"CO2                    : {day['kg_co2']:,.1f} kg  ({day['kg_co2'] / 1000:,.2f} tCO2)",
        f"Peak hour              : {day['peak_hour']:02d}:00  ({day['peak_hour_kwh']:,.1f} kWh in that hour)",
        f"Peak 15-minute demand  : {day['peak_kw']:,.1f} kW",
        f"Average assumed rate   : {day['mean_price_krw']:,.1f} KRW/kWh",
        "",
        "Model metrics",
        "-" * 60,
        f"Test MAE, served ensemble: {bundle['mae']:.4f} kWh per 15 minutes",
        f"Raw ensemble MAE      : {bundle['raw_mae']:.4f} kWh",
        f"Individual seed MAE mean +/- sample SD: {bundle['seed_metrics']['mean']:.3f} +/- {bundle['seed_metrics']['std']:.3f} kWh",
        f"Emission factor        : {ef['kg_per_kwh']:.4f} kg CO2/kWh, derived from the dataset's CO2 column",
        "",
        f"Load-shift scenarios (share shown: {share:.0%}, {mode})",
        "-" * 60,
        table_text,
        "",
        "Every row keeps the daily energy constant and stays at or below the day's",
        "original peak demand. CO2 is identical in every row because the emission",
        "factor is one fixed training-input ratio, so moving load between hours cannot change it.",
        "",
        "Tariff assumption (not verified): KEPCO industrial (B), high-voltage A, option II, energy charge only.",
        "        https://biz-energy.org/columns/tou-load-periods (OpenEnergy, 1 Sep 2026),",
        "        cross-checked: https://tsec.kr/blog/insight/factory-solar-bill-savings-calc/ (13 Nov 2026)",
        "Scope: energy charge only; base charge, climate charge, fuel-cost adjustment,",
        "industry fund and VAT are excluded, so this is not an actual bill.",
        "",
        "This is a course-project prototype on one plant's 2018 record. It is not an",
        "audited or certified calculation and it is not a CBAM declaration.",
    ]

    if renewable:
        r = renewable
        lines += [
            "",
            "Renewable energy scenario (WHAT-IF, every input is an assumption)",
            "-" * 60,
            f"PV capacity            : {r['capacity_kwp']:,.0f} kWp      (assumption)",
            f"Capacity factor        : {r['capacity_factor']:.0%}            (assumption)",
            f"Self-consumption share : {r['self_consume_share']:.0%}           (assumption)",
            f"Solar curve            : zero before {SUN_UP_HOUR:.0f}:00 and after {SUN_DOWN_HOUR:.0f}:00,",
            f"                         half-sine peaking at {SOLAR_PEAK_HOUR:.1f}:00  (assumption, not irradiance data)",
            f"Generation             : {r['generation_kwh']:,.0f} kWh on this day, peak {r['peak_generation_kw']:,.0f} kW (nameplate cap applied)",
            f"Self-consumed          : {r['self_consumed_kwh']:,.0f} kWh, {r['coverage']:.1%} of the day's load",
            f"Exported (not valued)  : {r['exported_kwh']:,.0f} kWh",
            f"CO2 avoided            : {r['kg_co2_avoided']:,.0f} kg",
            f"Money saved            : {r['krw_saved']:,.0f} KRW (energy charge on the intervals it offsets)",
            "This is a what-if on assumed solar output, not the plant's measured potential.",
        ]

    if cbam:
        c = cbam
        lines += [
            "",
            "CBAM indicative estimate (ELECTRICITY COMPONENT ONLY)",
            "-" * 60,
            f"Annual steel output    : {c['annual_output_t']:,.0f} t   (assumption)",
            f"Electricity per tonne  : {c['mwh_per_tonne']:.2f} MWh/t  (assumption)",
            f"Certificate price      : {c['ets_price_eur']:,.2f} EUR/tCO2  (assumption, not a live quote)",
            f"Dataset ratio          : {c['ef_kg_per_kwh']:.4f} kg CO2/kWh (from the dataset's CO2 column)",
            f"Electricity per tonne  : {c['kwh_per_tonne']:,.0f} kWh/t",
            f"Emissions per tonne    : {c['tco2_per_tonne']:.4f} tCO2/t (electricity only)",
            f"Total electricity CO2  : {c['total_tco2']:,.1f} tCO2 per year",
            f"Indicative cost        : {c['total_eur']:,.0f} EUR per year ({c['eur_per_tonne']:,.1f} EUR per tonne)",
            "NOT MODELLED: process emissions, precursors, free allocation, the product benchmark and",
            "the CN code. This is the electricity component of embedded emissions only. It is indicative,",
            "it is not a compliance calculation, and it is not a CBAM cost for the plant.",
        ]

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Self-check: recompute dashboard outputs
# --------------------------------------------------------------------------- #
def _self_check() -> None:
    data = load_sequences()
    models = load_ensemble()
    bundle = build_forecast_bundle(models, data)
    ef = emission_factor(data)
    index = bundle["demo_index"]
    stamps = bundle["demo_stamps"]
    day = daily_business_layer(bundle["forecast"][index], stamps, ef["kg_per_kwh"])
    table, context = scenario_table(bundle["forecast"][index], stamps, ef["kg_per_kwh"], share=0.5)

    print(f"demo window {index}: {stamps[0]:%A %d %B %Y %H:%M}, MAE {bundle['per_window_mae'][index]:.2f} kWh")
    print(f"test MAE ensemble: {bundle['mae']:.2f} kWh")
    print(f"emission factor : {ef['kg_per_kwh']:.6f} kg CO2/kWh")
    print(f"total energy    : {day['total_kwh']:,.1f} kWh")
    print(f"cost            : {day['cost_krw']:,.0f} KRW")
    print(f"CO2             : {day['kg_co2']:,.1f} kg")
    print(f"peak hour       : {day['peak_hour']:02d}:00")
    print(f"peak demand     : {day['peak_kw']:,.1f} kW")
    print()
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))


if __name__ == "__main__":
    _self_check()
