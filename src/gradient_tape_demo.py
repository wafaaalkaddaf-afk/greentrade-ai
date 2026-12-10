
"""Phase 3 - Manual training using GradientTape."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.models import build_neural_model
from src.train_neural import load_data


def gradient_tape_demo():

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    # 1. Load training data

    X_train, y_train, _, _, _, _ = load_data()

    X_batch = tf.convert_to_tensor(
        X_train[:64], dtype=tf.float32
    )

    y_batch = tf.convert_to_tensor(
        y_train[:64], dtype=tf.float32
    )

    # 2. Build a fresh model

    model = build_neural_model(
        model_type="lstm",
        learning_rate=0.001,
        clipnorm=1.0,
        seed=42
    )

    loss_fn = tf.keras.losses.MeanSquaredError()

    # 3. Calculate loss before training

    loss_before = loss_fn(
        y_batch,
        model(X_batch, training=False)
    )

    # 4. Manual forward pass

    with tf.GradientTape() as tape:

        predictions = model(
            X_batch, training=True
        )

        loss = loss_fn(y_batch, predictions)

    # 5. Calculate gradients

    gradients = tape.gradient(
        loss, model.trainable_variables
    )

    assert all(g is not None for g in gradients)

    for gradient in gradients:
        tf.debugging.assert_all_finite(
            gradient, "Invalid gradient"
        )

    # 6. Inspect gradient norms

    gradient_norm_before = float(
        tf.linalg.global_norm(gradients).numpy()
    )

    clipped_gradients = [
        tf.clip_by_norm(g, 1.0)
        for g in gradients
    ]

    gradient_norm_after = float(
        tf.linalg.global_norm(
            clipped_gradients
        ).numpy()
    )

    # 7. Update model weights
    # The optimizer applies clipnorm automatically.

    model.optimizer.apply_gradients(
        zip(gradients, model.trainable_variables)
    )

    # 8. Calculate loss after weight update

    loss_after = loss_fn(
        y_batch,
        model(X_batch, training=False)
    )

    before = float(loss_before.numpy())
    after = float(loss_after.numpy())

    assert np.isfinite([before, after]).all()

    results = {
        "model": "lstm",
        "optimizer": "adam",
        "batch_size": 64,
        "clipnorm": 1.0,
        "loss_before": before,
        "loss_after": after,
        "loss_decreased": after < before,
        "loss_reduction_percent": (
            (before - after) / before * 100
            if before > 0 else None
        ),
        "global_gradient_norm_before": (
            gradient_norm_before
        ),
        "global_gradient_norm_after": (
            gradient_norm_after
        )
    }

    # 9. Save demonstration results

    root = Path(__file__).resolve().parents[1]

    output_dir = root / "outputs" / "neural"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "gradient_tape_results.json",
        "w"
    ) as f:

        json.dump(results, f, indent=4)

    print("\nGradientTape Results:")
    print(json.dumps(results, indent=4))


if __name__ == "__main__":
    gradient_tape_demo()
