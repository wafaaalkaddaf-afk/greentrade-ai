"""Run reproducible baselines on validation data.

Run from repository root:
    python -m src.run_baselines --author "Your Name"
"""
import argparse
import csv
import datetime as dt
from pathlib import Path
import numpy as np
from src.data import build_datasets, load_config
from src.evaluate import all_metrics
from src.models import LastValue, RidgeBaseline, SeasonalNaive

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--author", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    np.random.seed(cfg["seed"])
    data = build_datasets(cfg)
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    print("Dataset report:", data["report"])

    baselines_cfg = cfg["baselines"]
    models = [
        SeasonalNaive(),
        LastValue(cfg["window"]["output_len"]),
        RidgeBaseline(baselines_cfg["ridge_alpha"], baselines_cfg["ridge_train_subsample"]),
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
        print(f'{model.name}: MAE={metrics["MAE"]:.4f} kWh, '
              f'RMSE={metrics["RMSE"]:.4f} kWh, R2={metrics["R2"]:.4f}')

    out = Path("experiments")
    out.mkdir(exist_ok=True)
    results_path = out / "baseline_results_reproduced.csv"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    log_path = out / "experiment_log_reproduced.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["run_id", "timestamp", "author"] + list(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        for i, row in enumerate(rows, 1):
            writer.writerow({"run_id": f"R{i:03d}", "timestamp": now,
                             "author": args.author, **row})
    print(f"Saved {results_path} and {log_path}")
    print("Test set was not evaluated; keep it for final model selection.")

if __name__ == "__main__":
    main()
