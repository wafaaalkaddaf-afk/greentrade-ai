"""Metrics, always computed in original units (kWh)."""
import numpy as np


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / ss_tot)


def to_kwh(y_scaled, mean, std):
    return y_scaled * std + mean


def all_metrics(y_scaled, p_scaled, mean, std):
    y, p = to_kwh(y_scaled, mean, std), to_kwh(p_scaled, mean, std)
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p)}


def forecast_metrics(y_scaled, p_scaled, mean, std):
    """Return point metrics plus the worst predicted windows."""
    y, p = to_kwh(y_scaled, mean, std), to_kwh(p_scaled, mean, std)
    window_mae = np.mean(np.abs(y - p), axis=1)
    order = np.argsort(window_mae)[::-1]
    categories = []
    for index in order[:20]:
        actual_max = float(np.max(y[index]))
        predicted_max = float(np.max(p[index]))
        actual_range = float(np.ptp(y[index]))
        mean_error = float(np.mean(p[index] - y[index]))
        if predicted_max < actual_max * 0.85:
            category = "Peak underprediction"
        elif predicted_max > actual_max * 1.15:
            category = "Peak overprediction"
        elif actual_range > 25.0 and np.max(np.abs(np.diff(y[index]))) > 8.0:
            category = "Rapid load transition"
        elif abs(mean_error) > 8.0:
            category = "Persistent level bias"
        else:
            category = "Unusual daily pattern"
        categories.append((int(index), category))
    worst = [
        {
            "rank": rank,
            "window_index": int(index),
            "MAE_kWh": float(window_mae[index]),
            "RMSE_kWh": float(np.sqrt(np.mean((y[index] - p[index]) ** 2))),
            "actual_mean_kWh": float(np.mean(y[index])),
            "predicted_mean_kWh": float(np.mean(p[index])),
            "actual_peak_kWh": float(np.max(y[index])),
            "predicted_peak_kWh": float(np.max(p[index])),
            "failure_category": category,
        }
        for rank, (index, category) in enumerate(categories, start=1)
    ]
    return all_metrics(y_scaled, p_scaled, mean, std), worst


def evaluate_final_on_test(root="."):
    """Evaluate baselines and all final seed models once on held-out test data."""
    import csv
    import json
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import yaml

    root = Path(root).resolve()
    with (root / "configs" / "config.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    from src.models import LastValue, RidgeBaseline, SeasonalNaive

    # Evaluate the exact saved preprocessing artifacts paired with the trained models.
    with np.load(root / "outputs" / "prepared_sequences.npz") as arrays:
        X_train, y_train = arrays["X_train"], arrays["y_train"]
        X_test, y_test = arrays["X_test"], arrays["y_test"]
    with np.load(root / "outputs" / "scaler_parameters.npz") as scalers:
        mean, std = scalers["target_mean"].item(), scalers["target_scale"].item()

    rows = []
    for model in (
        SeasonalNaive(cfg["forecast"]["horizon_length"]),
        LastValue(cfg["forecast"]["horizon_length"]),
        RidgeBaseline(cfg["baselines"]["ridge_alpha"], cfg["baselines"]["ridge_train_subsample"]),
    ):
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics, worst = forecast_metrics(y_test, predictions, mean, std)
        rows.append({"model": model.name, **metrics})

    import tensorflow as tf
    seed_predictions = []
    seed_metrics = []
    model_dir = root / "models"
    from src.predict import FINAL_SEEDS, resolve_model_paths
    paths = resolve_model_paths(root)
    for seed, model_path in zip(FINAL_SEEDS, paths):
        model = tf.keras.models.load_model(model_path, compile=False)
        prediction = model.predict(X_test, batch_size=256, verbose=0)
        seed_predictions.append(prediction)
        metrics, _ = forecast_metrics(y_test, prediction, mean, std)
        seed_metrics.append(metrics)
        rows.append({"model": f"Final LSTM seed {seed}", **metrics})


    ensemble = np.mean(seed_predictions, axis=0)
    ensemble_metrics, worst = forecast_metrics(y_test, ensemble, mean, std)
    rows.append({"model": "Final LSTM ensemble (3 seeds)", **ensemble_metrics})

    output = root / "experiments"
    output.mkdir(parents=True, exist_ok=True)
    seed_metric_values = [
        {metric: float(metric_row[metric]) for metric in ("MAE", "RMSE", "R2")}
        for metric_row in seed_metrics
    ]
    test_summary = {
        "seed_count": len(seed_metric_values),
        "seed_metrics": seed_metric_values,
    }
    for metric in ("MAE", "RMSE", "R2"):
        values = np.asarray([row[metric] for row in seed_metric_values], dtype=np.float64)
        test_summary[f"{metric}_mean"] = float(values.mean())
        test_summary[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0

    model_manifest = []
    for seed, path in zip(FINAL_SEEDS, paths):
        model_manifest.append({"seed": seed, "path": path.relative_to(root).as_posix(),
                               "size_bytes": path.stat().st_size})

    raw_kwh = to_kwh(ensemble, mean, std)
    clipped_kwh = np.maximum(raw_kwh, 0.0)
    actual_kwh = to_kwh(y_test, mean, std)
    deployment_postprocessing = {
        "protocol": "Frozen ensemble averaged in scaled space, inverse-scaled, then floored at zero; not used for model selection.",
        "negative_steps_clipped": int(np.sum(raw_kwh < 0)),
        "total_steps": int(raw_kwh.size),
        "MAE": mae(actual_kwh, clipped_kwh),
        "RMSE": rmse(actual_kwh, clipped_kwh),
        "R2": r2(actual_kwh, clipped_kwh),
    }
    with (output / "test_results.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "baselines_and_final": rows,
                "seed_metrics": seed_metrics,
                "worst_20_windows": worst,
                "test_summary": test_summary,
                "model_manifest": model_manifest,
                "deployment_postprocessing": deployment_postprocessing,
                "evaluation_protocol": "Held-out test set; 53 non-overlapping 96-step target blocks; metrics in original kWh.",
                "proposed_error_fix": "Add a 168-hour or multi-scale seasonal context path and explicitly train/test on unusual peak transitions.",
            },
            f,
            indent=2,
        )

    with (output / "test_worst_20.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(worst[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(worst)

    y_actual = to_kwh(y_test, mean, std).reshape(-1)
    y_pred = to_kwh(ensemble, mean, std).reshape(-1)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_actual, y_pred, s=8, alpha=0.25)
    limit = max(float(y_actual.max()), float(y_pred.max()))
    ax.plot([0, limit], [0, limit], "r--", label="Ideal")
    ax.set_xlabel("Actual (kWh)")
    ax.set_ylabel("Predicted (kWh)")
    ax.set_title("Final LSTM ensemble: predicted vs actual")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "test_predicted_vs_actual.png", dpi=150)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    evaluate_final_on_test()
