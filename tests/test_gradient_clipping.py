
"""Controlled verification of per-tensor gradient clipping."""

import json
from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")


def test_gradient_clipping():

    clipnorm = 1.0

    # Controlled synthetic gradients
    gradients = {
        "small_gradient": tf.constant(
            [0.3, 0.4], dtype=tf.float32
        ),
        "large_gradient": tf.constant(
            [3.0, 4.0], dtype=tf.float32
        )
    }

    results = {}

    for name, gradient in gradients.items():

        norm_before = float(
            tf.norm(gradient).numpy()
        )

        clipped_gradient = tf.clip_by_norm(
            gradient, clipnorm
        )

        norm_after = float(
            tf.norm(clipped_gradient).numpy()
        )

        # Verify the optimizer's actual clipping behavior
        variable = tf.Variable([0.0, 0.0])

        optimizer = tf.keras.optimizers.SGD(
            learning_rate=1.0,
            clipnorm=clipnorm
        )

        optimizer.apply_gradients(
            [(gradient, variable)]
        )

        effective_gradient = -variable.numpy()

        np.testing.assert_allclose(
            effective_gradient,
            clipped_gradient.numpy(),
            atol=1e-6
        )

        assert norm_after <= clipnorm + 1e-6

        results[name] = {
            "gradient_before": gradient.numpy().tolist(),
            "gradient_after": clipped_gradient.numpy().tolist(),
            "norm_before": norm_before,
            "norm_after": norm_after,
            "clipping_applied": norm_before > clipnorm,
            "optimizer_clipping_verified": True
        }

    assert np.isclose(
        results["small_gradient"]["norm_after"], 0.5
    )

    assert np.isclose(
        results["large_gradient"]["norm_after"], 1.0
    )

    root = Path(__file__).resolve().parents[1]

    output_dir = root / "outputs" / "neural"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "gradient_clipping_results.json",
        "w"
    ) as f:

        json.dump(results, f, indent=4)

    print(json.dumps(results, indent=4))

    print("\nGradient clipping verification PASSED!")


if __name__ == "__main__":
    test_gradient_clipping()
