"""Phase 4 experiment runner: tuning, ablations and the 3-seed final configuration.

Run from the repository root:
    python -m src.run_experiments --author "Your Name" --stage tune
    python -m src.run_experiments --author "Your Name" --stage final

Only training and validation arrays are loaded. Held-out evaluation is separate.
Finished runs are skipped, so an interrupted Colab session can simply be restarted.
"""
import argparse
import csv
import datetime as dt
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.evaluate import all_metrics

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "experiments" / "phase4"
LOG_PATH = ROOT / "experiments" / "phase4_experiment_log.csv"
SUMMARY_PATH = ROOT / "experiments" / "phase4_results.md"
N_HISTORY = 6  # the first 6 channels are measurements, the last 5 are calendar features

SETTINGS = ["model", "units", "dropout", "activation", "learning_rate", "batch_size",
            "optimizer", "clipnorm", "shuffle", "calendar_features", "noise", "seed"]
FIELDS = ["run_id", "date", "author", "study"] + SETTINGS + [
    "parameters", "epochs_trained", "best_epoch", "training_time_seconds",
    "train_mae_kwh", "train_rmse_kwh", "val_mae_kwh", "val_rmse_kwh", "val_r2",
    "test_mae_kwh", "test_rmse_kwh", "test_r2"]  # retained for historical log compatibility


def load_plan(path=ROOT / "configs" / "phase4.yaml"):
    """Read the Phase 4 experiment plan."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def tuning_runs(plan):
    """Return (run_id, study, settings): the reference plus one-change-at-a-time runs."""
    ref = plan["reference"]
    runs = [("reference", "reference", dict(ref))]
    for factor, values in plan["tuning"].items():
        for value in values:
            runs.append((f"tune_{factor}_{value}", f"tune_{factor}", {**ref, factor: value}))
    for name, variants in plan["ablations"].items():
        for changes in variants:
            suffix = "_".join(str(v) for v in changes.values())
            runs.append((f"abl_{name}_{suffix}", f"abl_{name}", {**ref, **changes}))
    return runs


def best_settings(plan, rows):
    """Take, for each tuned factor, the value with the lowest validation MAE."""
    by_id = {row["run_id"]: row for row in rows}
    missing = [run_id for run_id, _, _ in tuning_runs(plan) if run_id not in by_id]
    if missing:
        raise SystemExit(f"Run --stage tune first. Missing runs: {missing}")
    best = dict(plan["reference"])
    for factor, values in plan["tuning"].items():
        candidates = {best[factor]: float(by_id["reference"]["val_mae_kwh"])}
        for value in values:
            candidates[value] = float(by_id[f"tune_{factor}_{value}"]["val_mae_kwh"])
        best[factor] = min(candidates, key=candidates.get)
    return best



def final_settings(plan, rows):
    """Resume the already frozen historical final configuration.

    For a fresh experiment, choose the best *observed* reference/tuning/combined
    validation result. Ablations are diagnostic, not selection candidates.
    """
    frozen = [r for r in rows if r["study"] == "final"]
    ref = plan["reference"]
    if frozen:
        candidates = frozen
        rows_settings = [{k: _coerce_setting(r[k], ref.get(k, 0.0))
                          for k in SETTINGS if k != "seed"} for r in candidates]
        if any(settings != rows_settings[0] for settings in rows_settings[1:]):
            raise ValueError("Final seed rows have inconsistent hyperparameters.")
        return {**rows_settings[0], "seed": ref["seed"]}
    candidates = [r for r in rows if r["study"] in ("reference", "selected_validation")
                  or r["study"].startswith("tune_")]
    if not candidates:
        raise ValueError("No validation selection candidates.")
    winner = min(candidates, key=lambda r: float(r["val_mae_kwh"]))
    return {k: _coerce_setting(winner[k], ref.get(k, 0.0)) for k in SETTINGS}


def _coerce_setting(value, template):
    if isinstance(template, bool):
        if str(value).lower() not in ("true", "false"):
            raise ValueError(f"Invalid boolean setting: {value}")
        return str(value).lower() == "true"
    return type(template)(value)

def read_log():
    """Return the logged runs, or an empty list if there is no log yet."""
    if not LOG_PATH.exists():
        return []
    with LOG_PATH.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_log(row):
    """Append one finished run to the experiment table."""
    is_new = not LOG_PATH.exists()
    if not is_new:
        with LOG_PATH.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        if header != FIELDS:
            raise ValueError("Phase 4 log header mismatch; migrate the log before appending.")
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def load_train_val():
    """Load only training and validation windows plus the target scaler."""
    with np.load(ROOT / "outputs" / "prepared_sequences.npz") as data:
        arrays = [data[k] for k in ("X_train", "y_train", "X_val", "y_val")]
    with np.load(ROOT / "outputs" / "scaler_parameters.npz") as scaler:
        mean, scale = scaler["target_mean"].item(), scaler["target_scale"].item()
    return (*arrays, mean, scale)


def plot_history(run_id, history):
    """Save the training/validation loss curve of one run."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["loss"], label="Training loss")
    ax.plot(history["val_loss"], label="Validation loss")
    ax.set(title=run_id, xlabel="Epoch", ylabel="MSE (scaled)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{run_id}_curve.png", dpi=150)
    plt.close(fig)


def train_one(run_id, study, settings, plan, author, data):
    """Train one configuration, save its artefacts and return its log row."""
    import tensorflow as tf
    from src.models import build_neural_model

    X_train, y_train, X_val, y_val, mean, scale = data
    if not settings["calendar_features"]:
        X_train, X_val = X_train[..., :N_HISTORY], X_val[..., :N_HISTORY]

    # Augmentation: Gaussian noise on the training windows only, never on validation.
    noise = float(settings.get("noise", 0.0))
    if noise > 0:
        rng = np.random.default_rng(settings["seed"])
        X_train = X_train + rng.normal(0.0, noise, X_train.shape).astype(X_train.dtype)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(settings["seed"])
    model = build_neural_model(
        model_type=settings["model"], input_shape=X_train.shape[1:], horizon=y_train.shape[1],
        units=settings["units"], dropout=settings["dropout"], activation=settings["activation"],
        learning_rate=settings["learning_rate"], optimizer_name=settings["optimizer"],
        clipnorm=settings["clipnorm"], seed=settings["seed"])

    stopper = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=plan["patience"], restore_best_weights=True)
    start = time.perf_counter()
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=plan["max_epochs"],
        batch_size=settings["batch_size"], shuffle=settings["shuffle"],
        callbacks=[stopper], verbose=2).history
    elapsed = time.perf_counter() - start

    # restore_best_weights only applies when training stops early in some Keras versions.
    if stopper.best_weights is not None:
        model.set_weights(stopper.best_weights)

    train = all_metrics(y_train, model.predict(X_train, batch_size=256, verbose=0), mean, scale)
    val = all_metrics(y_val, model.predict(X_val, batch_size=256, verbose=0), mean, scale)
    with (OUT_DIR / f"{run_id}_history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "val_loss"])
        writer.writerows(zip(range(1, len(history["loss"]) + 1),
                             history["loss"], history["val_loss"]))
    plot_history(run_id, history)
    if study == "final":
        model.save(OUT_DIR / f"{run_id}.keras")
        model_dir = ROOT / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model.save(model_dir / f"{run_id}.keras")

    return {
        "run_id": run_id, "date": dt.date.today().isoformat(), "author": author, "study": study,
        **{k: settings.get(k, 0.0) for k in SETTINGS},
        "parameters": model.count_params(), "epochs_trained": len(history["loss"]),
        "best_epoch": int(np.argmin(history["val_loss"])) + 1,
        "training_time_seconds": round(elapsed, 1),
        "train_mae_kwh": train["MAE"], "train_rmse_kwh": train["RMSE"],
        "val_mae_kwh": val["MAE"], "val_rmse_kwh": val["RMSE"], "val_r2": val["R2"],
        "test_mae_kwh": "",
        "test_rmse_kwh": "",
        "test_r2": "",
    }


def write_summary(plan):
    """Regenerate the Markdown result tables from the experiment log."""
    rows = read_log()
    by_id = {r["run_id"]: r for r in rows}
    lines = ["# Phase 4 results (validation set, generated from the log)", ""]
    studies = [s for s in dict.fromkeys(r["study"] for r in rows) if s not in ("reference", "final")]
    for study in studies:
        lines += [f"## {study}", "",
                  "| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in [by_id[i] for i in ["reference"] if i in by_id] + [r for r in rows if r["study"] == study]:
            lines.append(
                f"| {r['run_id']} | {r['parameters']} | {r['best_epoch']} | "
                f"{float(r['train_mae_kwh']):.3f} | {float(r['val_mae_kwh']):.3f} | "
                f"{float(r['val_rmse_kwh']):.3f} | {float(r['val_r2']):.4f} |")
        lines.append("")
    final = [r for r in rows if r["study"] == "final"]
    if final:
        eligible = [r for r in rows if r["study"] in ("reference", "selected_validation") or r["study"].startswith("tune_")]
        winner = min(eligible, key=lambda r: float(r["val_mae_kwh"]))
        lines += ["## Selection protocol", "",
                  f"Best observed validation candidate: {winner['run_id']} ({float(winner['val_mae_kwh']):.4f} kWh).",
                  "Existing final seeds retain their historically frozen settings; they are not reselected after test evaluation.", ""]
        settings = {k: final[0][k] for k in SETTINGS if k != "seed"}
        lines += ["## Final configuration", "", f"`{settings}`", "",
                  f"Seeds: {', '.join(r['seed'] for r in final)}", ""]
        for key in ("val_mae_kwh", "val_rmse_kwh", "val_r2",
                    "test_mae_kwh", "test_rmse_kwh", "test_r2"):
            available = [float(r[key]) for r in final if r.get(key) not in (None, "", "")]
            if not available:
                continue
            values = np.array(available)
            std = values.std(ddof=1) if len(values) > 1 else 0.0
            lines.append(f"- {key}: {values.mean():.4f} ± {std:.4f}")
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", required=True)
    parser.add_argument("--stage", choices=["tune", "select", "final"], required=True)
    args = parser.parse_args()

    plan = load_plan()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "tune":
        runs = tuning_runs(plan)
    elif args.stage == "select":
        # Train the combined best configuration once on validation data before
        # committing to the multi-seed final evaluation. This confirms that
        # independently selected one-factor settings work together.
        best = best_settings(plan, read_log())
        runs = [("selected_validation", "selected_validation", best)]
    else:
        rows = read_log()
        if not any(r["run_id"] == "selected_validation" for r in rows):
            raise SystemExit("Run --stage select first; the combined configuration must be checked on validation data before final seeds.")
        best = final_settings(plan, rows)
        runs = [(f"final_seed{s}", "final", {**best, "seed": s}) for s in plan["final_seeds"]]

    done = {r["run_id"] for r in read_log()}
    data = load_train_val()
    for number, (run_id, study, settings) in enumerate(runs, 1):
        if run_id in done:
            artifacts = [OUT_DIR / f"{run_id}_history.csv", OUT_DIR / f"{run_id}_curve.png"]
            if study == "final":
                artifacts += [ROOT / "models" / f"{run_id}.keras"]
            if not all(path.is_file() for path in artifacts):
                raise FileNotFoundError(f"Logged run {run_id} has missing artifacts: {artifacts}")
            print(f"[{number}/{len(runs)}] {run_id}: already logged, skipped")
            continue
        print(f"\n[{number}/{len(runs)}] {run_id}")
        append_log(train_one(run_id, study, settings, plan, args.author, data))
        write_summary(plan)
    write_summary(plan)
    print(f"Done. Log: {LOG_PATH}\nTables: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
