"""Run reproducible baselines on validation data.

Run from repository root:
    python -m src.run_baselines --author "Your Name"

Integration contract:
    src.data must expose build_datasets(cfg), returning:
      {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "feature_names": [...],
        "target_mean": float,
        "target_std": float,
        "report": ...
      }

The config is the project YAML layout: project.seed, forecast.input_length,
forecast.horizon_length, and optional baselines.ridge_alpha /
baselines.ridge_train_subsample.
"""
import argparse
import csv
import datetime as dt
from pathlib import Path

import numpy as np
import yaml

from src.data import build_datasets
from src.evaluate import all_metrics
from src.models import LastValue, RidgeBaseline, SeasonalNaive


def load_project_config(config_path: str) -> dict:
    """Load the repository YAML and add aliases expected by the baseline code."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    project = cfg.get("project", {})
    forecast = cfg.get("forecast", {})
    baselines = cfg.setdefault("baselines", {})

    # Preserve the supplied config structure while adding stable convenience keys.
    cfg["seed"] = int(project.get("seed", cfg.get("seed", 42)))
    cfg["window"] = {
        "input_len": int(forecast.get("input_length", 96)),
        "output_len": int(forecast.get("horizon_length", 96)),
    }
    baselines.setdefault("ridge_alpha", 1.0)
    baselines.setdefault("ridge_train_subsample", None)  # None = use all windows

    if cfg["window"]["input_len"] <= 0 or cfg["window"]["output_len"] <= 0:
        raise ValueError("forecast.input_length and forecast.horizon_length must be positive.")

    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--author", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_project_config(args.config)
    np.random.seed(cfg["seed"])

    # Member 2's data pipeline is the single source of truth for preprocessing.
    # build_datasets must accept the supplied config layout (including its aliases).
    data = build_datasets(cfg)
    required_keys = {"train", "val", "feature_names", "target_mean", "target_std"}
    missing = required_keys.difference(data)
    if missing:
        raise KeyError(
            "src.data.build_datasets(cfg) is missing required return keys: "
            + ", ".join(sorted(missing))
        )

    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    print("Dataset report:", data.get("report", "No report returned by data pipeline."))

    baselines_cfg = cfg["baselines"]
    models = [
        SeasonalNaive(cfg["window"]["output_len"]),
        LastValue(cfg["window"]["output_len"]),
        RidgeBaseline(
            baselines_cfg["ridge_alpha"],
            baselines_cfg["ridge_train_subsample"],
        ),
    ]

    rows = []
    for model in models:
        model.fit(Xtr, ytr)
        pred = model.predict(Xva)
        metrics = all_metrics(yva, pred, data["target_mean"], data["target_std"])

        row = {
            "model": model.name,
            "split": "validation",
            "seed": cfg["seed"],
            "input_steps": cfg["window"]["input_len"],
            "forecast_steps": cfg["window"]["output_len"],
            "feature_count": len(data["feature_names"]),
            "evaluation_windows": len(yva),
            "MAE_kWh": metrics["MAE"],
            "RMSE_kWh": metrics["RMSE"],
            "R2": metrics["R2"],
        }
        rows.append(row)
        print(
            f'{model.name}: MAE={metrics["MAE"]:.4f} kWh, '
            f'RMSE={metrics["RMSE"]:.4f} kWh, R2={metrics["R2"]:.4f}'
        )

    if not rows:
        raise RuntimeError("No baseline results were produced.")

    output_dir = Path("experiments")
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "baseline_results_reproduced.csv"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    log_path = output_dir / "experiment_log_reproduced.csv"
    fields = ["run_id", "timestamp", "author"] + list(rows[0].keys())
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows, start=1):
            writer.writerow({
                "run_id": f"R{i:03d}",
                "timestamp": now,
                "author": args.author,
                **row,
            })

    print(f"Saved {results_path} and {log_path}")
    print("Test set was not evaluated; keep it for final model selection.")


if __name__ == "__main__":
    main()
