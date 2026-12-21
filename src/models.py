"""Baselines (neural models are added later by the Model Architect)."""
import numpy as np
from sklearn.linear_model import Ridge


class SeasonalNaive:
    """Tomorrow = today: repeat the last horizon readings."""
    name = "Seasonal naive (tomorrow = today)"

    def __init__(self, output_len=96):
        self.output_len = output_len

    def fit(self, X, y):
        return self

    def predict(self, X):
        if X.shape[1] < self.output_len:
            raise ValueError(
                f"Seasonal naive needs at least {self.output_len} input steps."
            )
        return X[:, -self.output_len:, 0]


class LastValue:
    """Repeat the last observed value for all 96 future steps."""
    name = "Last value"

    def __init__(self, output_len=96):
        self.output_len = output_len

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.repeat(X[:, -1, 0:1], self.output_len, axis=1)


class RidgeBaseline:
    """Linear model on the flattened input window."""
    name = "Ridge regression"

    def __init__(self, alpha=10.0, max_samples=None):
        self.model = Ridge(alpha=alpha)
        self.max_samples = max_samples  # cap on training windows (evenly spaced); None = use all

    def fit(self, X, y):
        if self.max_samples and len(X) > self.max_samples:
            idx = np.linspace(0, len(X) - 1, self.max_samples).astype(int)
            X, y = X[idx], y[idx]
        self.model.fit(X.reshape(len(X), -1), y)
        return self

    def predict(self, X):
        return self.model.predict(X.reshape(len(X), -1))


# ==========================================
# PHASE 3 - Neural Network Models
# ==========================================

def build_neural_model(
    model_type,
    input_shape=(96, 11),
    horizon=96,
    units=64,
    dropout=0.2,
    activation="tanh",
    learning_rate=0.001,
    optimizer_name="adam",
    clipnorm=1.0,
    seed=42
):
    """Build and compile a recurrent forecasting model."""

    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(seed)

    recurrent_layers = {
        "simplernn": layers.SimpleRNN,
        "lstm": layers.LSTM,
        "gru": layers.GRU
    }

    model_type = model_type.lower()

    if model_type not in recurrent_layers:
        raise ValueError(f"Unknown model: {model_type}")

    recurrent_class = recurrent_layers[model_type]
    recurrent_kwargs = {
        "units": units,
        "activation": activation,
        "return_sequences": False,
        "name": "recurrent_layer",
    }
    if activation.lower() == "relu":
        recurrent_kwargs.update({
            "kernel_initializer": "he_uniform",
            "recurrent_initializer": "orthogonal",
        })

    model = keras.Sequential([
        keras.Input(
            shape=input_shape,
            name="input_window"
        ),

        recurrent_class(**recurrent_kwargs),

        layers.Dropout(
            rate=dropout,
            name="dropout"
        ),

        layers.Dense(
            units=horizon,
            activation="linear",
            name="forecast_output"
        )

    ], name=f"GreenTrade_{model_type}")

    optimizer_name = optimizer_name.lower()

    if optimizer_name == "adam":
        optimizer = keras.optimizers.Adam(
            learning_rate=learning_rate,
            clipnorm=clipnorm
        )

    elif optimizer_name == "sgd":
        optimizer = keras.optimizers.SGD(
            learning_rate=learning_rate,
            clipnorm=clipnorm
        )

    elif optimizer_name == "sgd_momentum":
        optimizer = keras.optimizers.SGD(
            learning_rate=learning_rate,
            momentum=0.9,
            clipnorm=clipnorm
        )

    else:
        raise ValueError(
            f"Unknown optimizer: {optimizer_name}"
        )

    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=["mae"]
    )

    return model
