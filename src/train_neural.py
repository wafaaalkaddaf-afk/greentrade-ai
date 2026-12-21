
"""Phase 3 - Neural network training pipeline."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.models import build_neural_model


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs" / "neural"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load configuration

def load_config():
    with open(ROOT / "configs" / "config.yaml") as f:
        return yaml.safe_load(f)


# 2. Load prepared data

def load_data():

    with np.load(
        ROOT / "outputs" / "prepared_sequences.npz"
    ) as data:

        X_train = data["X_train"]
        y_train = data["y_train"]

        X_val = data["X_val"]
        y_val = data["y_val"]

    with np.load(
        ROOT / "outputs" / "scaler_parameters.npz"
    ) as scaler:

        target_mean = scaler["target_mean"].item()
        target_scale = scaler["target_scale"].item()

    return (
        X_train, y_train,
        X_val, y_val,
        target_mean, target_scale
    )


# 3. Calculate original-scale metrics

def calculate_metrics(y_true, y_pred, mean, scale):

    y_true = y_true.astype(np.float64) * scale + mean
    y_pred = y_pred.astype(np.float64) * scale + mean

    errors = y_true - y_pred

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    r2 = (
        float(1 - ss_res / ss_tot)
        if ss_tot > 0 else None
    )

    return {
        "mae_kwh": float(mae),
        "mse_kwh2": float(mse),
        "rmse_kwh": float(rmse),
        "r2": r2
    }


# 4. Save learning curves

def save_learning_curves(history, run_name):

    epochs = range(
        1, len(history["loss"]) + 1
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        epochs, history["loss"],
        label="Training Loss"
    )

    ax.plot(
        epochs, history["val_loss"],
        label="Validation Loss"
    )

    ax.set_title(f"{run_name} - Learning Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (Scaled)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{run_name}_learning_curve.png",
        dpi=200
    )

    plt.close(fig)


def load_cached_results(run_name, expected_settings, output_dir=OUTPUT_DIR, force=False):
    """Return completed results when their saved artifacts match this run."""
    if force:
        return None

    model_path = output_dir / f"{run_name}.keras"
    results_path = output_dir / f"{run_name}_results.json"
    history_path = output_dir / f"{run_name}_history.csv"
    curve_path = output_dir / f"{run_name}_learning_curve.png"
    incomplete_path = output_dir / f"{run_name}.incomplete"
    if incomplete_path.exists():
        return None
    if not all(path.is_file() for path in (model_path, results_path, history_path, curve_path)):
        return None

    with results_path.open("r", encoding="utf-8") as results_file:
        results = json.load(results_file)

    saved_settings = results.get("training_config")
    if saved_settings is not None:
        matches = saved_settings == expected_settings
    else:
        # Older result files predate the full settings fingerprint.
        legacy_keys = (
            "model", "optimizer", "seed", "units", "dropout",
            "learning_rate", "batch_size", "clipnorm",
        )
        matches = all(results.get(key) == expected_settings[key] for key in legacy_keys)

    if not matches:
        return None
    return results


# 5. Train one model

def train_model(model_type, optimizer_name=None, force=False):

    config = load_config()

    neural = config["neural_models"]
    training = config["training"]

    optimizer_name = (
        optimizer_name or training["optimizer"]
    )

    seed = config["project"]["seed"]

    run_name = f"{model_type}_{optimizer_name}"
    expected_settings = {
        "model": model_type,
        "optimizer": optimizer_name,
        "seed": seed,
        "units": neural["units"],
        "dropout": neural["dropout"],
        "activation": neural["activation"],
        "learning_rate": training["learning_rate"],
        "batch_size": training["batch_size"],
        "clipnorm": training["clipnorm"],
        "epochs": training["epochs"],
        "early_stopping_patience": training["early_stopping_patience"],
        "restore_best_weights": training["restore_best_weights"],
        "shuffle": training["shuffle"],
    }

    cached_results = load_cached_results(
        run_name, expected_settings, output_dir=OUTPUT_DIR, force=force
    )
    if cached_results is not None:
        print(f"\n{run_name}: using saved model and results (skipping training).")
        print("\nSaved Training Results:")
        print(json.dumps(cached_results, indent=4))
        print("Use --force to train this run again.")
        return cached_results

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    (
        X_train, y_train,
        X_val, y_val,
        mean, scale
    ) = load_data()
    incomplete_path = OUTPUT_DIR / f"{run_name}.incomplete"
    incomplete_path.write_text("Training is in progress or did not finish.\n", encoding="utf-8")

    model = build_neural_model(
        model_type=model_type,
        input_shape=X_train.shape[1:],
        horizon=y_train.shape[1],
        units=neural["units"],
        dropout=neural["dropout"],
        activation=neural["activation"],
        learning_rate=training["learning_rate"],
        optimizer_name=optimizer_name,
        clipnorm=training["clipnorm"],
        seed=seed
    )

    model.summary() 

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=training["early_stopping_patience"],
        restore_best_weights=training["restore_best_weights"],
        mode="min"
    )

    csv_logger = tf.keras.callbacks.CSVLogger(
        str(OUTPUT_DIR / f"{run_name}_history.csv")
    )

    start_time = time.perf_counter()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=training["epochs"],
        batch_size=training["batch_size"],
        shuffle=training["shuffle"],
        callbacks=[early_stopping, csv_logger],
        verbose=1
    )

    elapsed = time.perf_counter() - start_time

    predictions = model.predict(
        X_val,
        batch_size=training["batch_size"],
        verbose=0
    )

    metrics = calculate_metrics(
        y_val, predictions, mean, scale
    )

    best_epoch = int(
        np.argmin(history.history["val_loss"]) + 1
    )

    results = {
        "training_config": expected_settings,
        "model": model_type,
        "optimizer": optimizer_name,
        "seed": seed,
        "parameters": model.count_params(),
        "units": neural["units"],
        "dropout": neural["dropout"],
        "learning_rate": training["learning_rate"],
        "batch_size": training["batch_size"],
        "clipnorm": training["clipnorm"],
        "epochs_trained": len(history.history["loss"]),
        "best_epoch": best_epoch,
        "best_val_loss": float(
            min(history.history["val_loss"])
        ),
        "training_time_seconds": elapsed,
        "validation_metrics": metrics
    }

    model.save(
        OUTPUT_DIR / f"{run_name}.keras"
    )

    with open(
        OUTPUT_DIR / f"{run_name}_results.json", "w"
    ) as f:

        json.dump(results, f, indent=4)

    save_learning_curves(
        history.history, run_name
    )
    incomplete_path.unlink()

    print("\nTraining Results:")
    print(json.dumps(results, indent=4))

    return results


# 6. Run from terminal

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["simplernn", "lstm", "gru", "all"],
        default="all"
    )

    parser.add_argument(
        "--optimizer",
        choices=["adam", "sgd", "sgd_momentum"],
        default=None
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain even when matching completed results already exist."
    )

    args = parser.parse_args()

    models = (
        load_config()["neural_models"]["types"]
        if args.model == "all"
        else [args.model]
    )

    for model_type in models:

        train_model(
            model_type,
            args.optimizer,
            force=args.force,
        )
