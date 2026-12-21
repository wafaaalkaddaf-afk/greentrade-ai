"""Reconcile the Phase 3 log with output JSON/history without overwriting historical rows.

Run after a new training run. Unknown historical run dates/authors are left blank.
For a new run, supply --author and/or --date only when known.
"""
import argparse
import csv
import json
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]


def sync(root=ROOT, author="", date=""):
    root = Path(root)
    log = root / "experiments" / "phase3_experiment_log.csv"
    with log.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        rows = list(reader)
    for name in ("artifact_status", "artifact_source"):
        if name not in fields:
            fields.append(name)
    next_id = max((int(r["experiment_id"].split("-")[-1]) for r in rows), default=0) + 1
    for source in sorted((root / "outputs" / "neural").glob("*_results.json")):
        data = json.loads(source.read_text())
        if "validation_metrics" not in data:
            continue
        m = data["validation_metrics"]
        related = [r for r in rows if r["model"] == data["model"] and
                   r["optimizer"] == data["optimizer"]]
        for r in related:
            r["artifact_status"] = "historical_run"
            r["artifact_source"] = ""
        def matches(r):
            return (int(r["epochs_trained"]) == data["epochs_trained"] and
                    int(r["best_epoch"]) == data["best_epoch"] and
                    math.isclose(float(r["val_mae_kwh"]), m["mae_kwh"], abs_tol=1e-5) and
                    math.isclose(float(r["training_time_seconds"]), data["training_time_seconds"], abs_tol=0.01))
        current = next((r for r in related if matches(r)), None)
        if current is None:
            cfg = data.get("training_config", {})
            history_path = source.with_name(source.name.replace("_results.json", "_history.csv"))
            with history_path.open(newline="") as f:
                history = list(csv.DictReader(f))
            best = min(history, key=lambda r: float(r["val_loss"]))
            current = {k: data.get(k, "") for k in fields}
            current.update(experiment_id=f"P3-{next_id:03d}", phase=3,
                           momentum={"sgd": 0.0, "sgd_momentum": 0.9}.get(data["optimizer"], ""),
                           max_epochs=cfg.get("epochs", 50), patience=cfg.get("early_stopping_patience", 10),
                           val_mae_kwh=m["mae_kwh"], val_mse_kwh2=m["mse_kwh2"],
                           val_rmse_kwh=m["rmse_kwh"], val_r2=m["r2"],
                           train_loss_scaled_at_best_epoch=best["loss"],
                           train_mae_scaled_at_best_epoch=best.get("mae", ""),
                           status="completed", author=author, date=date)
            rows.append(current)
            next_id += 1
        current["artifact_status"] = "matches_saved_artifact"
        current["artifact_source"] = source.relative_to(root).as_posix()
    with log.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", default="")
    parser.add_argument("--date", default="")
    args = parser.parse_args()
    rows = sync(author=args.author, date=args.date)
    print(f"Reconciled {len(rows)} Phase 3 experiment records.")
