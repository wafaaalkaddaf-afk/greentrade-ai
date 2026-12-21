
"""Verify Phase 3 neural model shapes and parameters."""

import numpy as np
from src.models import build_neural_model


EXPECTED_PARAMS = {
    "simplernn": 11104,
    "lstm": 25696,
    "gru": 21024
}


def verify_models():
    dummy_input = np.zeros(
        (2, 96, 11),
        dtype=np.float32
    )

    for model_type, expected in EXPECTED_PARAMS.items():

        print("\n" + "=" * 50)
        print(f"Testing: {model_type.upper()}")
        print("=" * 50)

        model = build_neural_model(model_type)

        model.summary()

        actual_params = model.count_params()

        assert actual_params == expected, (
            f"Expected {expected}, got {actual_params}"
        )

        predictions = model(
            dummy_input,
            training=False
        )

        assert tuple(predictions.shape) == (2, 96)

        assert np.isfinite(predictions.numpy()).all()

        print(f"Expected parameters: {expected}")
        print(f"Actual parameters: {actual_params}")
        print(f"Output shape: {predictions.shape}")
        print("PASSED")

    print("\nAll three neural models passed!")


def test_relu_lstm_is_finite():
    model = build_neural_model(
        "lstm",
        input_shape=(96, 11),
        horizon=96,
        activation="relu",
        seed=42,
    )
    predictions = model(
        np.zeros((2, 96, 11), dtype=np.float32),
        training=False,
    )
    assert tuple(predictions.shape) == (2, 96)
    assert np.isfinite(predictions.numpy()).all()


if __name__ == "__main__":
    verify_models()
