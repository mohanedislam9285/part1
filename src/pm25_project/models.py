"""Part 2 model construction and training.

The primary learned model is the CNN-LSTM assigned to the group in
``src/configs/project.yaml``. Baseline predictors (persistence and a one-week
seasonal naive) read the origin-safe history that :mod:`pm25_project.sequences`
already placed in each window, so every model is scored on exactly the same
eligible examples.

TensorFlow is imported lazily inside the neural-network helpers so that the
baseline and tabular paths stay importable without the deep-learning extra.

CNN-LSTM fitting is deliberately split into two phases so that the inner
validation tail is never used as both fitting data and the early-stopping
validation set:

1. :func:`train_cnn_lstm` trains on the chronological *fitting segment* and
   early-stops on the later *inner tail*; this chooses hyperparameters and the
   stopping epoch.
2. :func:`fit_cnn_lstm_fixed` refits on the full permitted training data for that
   frozen epoch count, with no validation set.

The orchestration lives in :mod:`pm25_project.part2`.
"""

from __future__ import annotations

import numpy as np

# Predeclared, bounded search space for the CNN-LSTM. Kept small on purpose so
# the tuning budget is fair and inexpensive; every value is recorded.
CNN_LSTM_SEARCH_SPACE: dict[str, list] = {
    "filters": [16, 32],
    "kernel_size": [3],
    "lstm_units": [32, 64],
    "dense_units": [32],
    "dropout": [0.0, 0.2],
    "learning_rate": [0.001],
    "batch_size": [64],
}

# Ridge search space for the tabular comparator.
RIDGE_SEARCH_SPACE: dict[str, list] = {"alpha": [0.1, 1.0, 10.0]}


def set_global_seed(seed: int) -> None:
    """Seed python/numpy and the Keras backend for reproducible runs."""
    import random

    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_cnn_lstm(input_shape: tuple[int, int], settings: dict, seed: int):
    """Causal Conv1D -> layer norm -> ReLU -> dropout -> pool -> LSTM -> dense -> 1."""
    import tensorflow as tf

    set_global_seed(seed)
    inputs = tf.keras.Input(shape=input_shape, name="sequence")
    x = tf.keras.layers.Conv1D(
        filters=int(settings["filters"]),
        kernel_size=int(settings["kernel_size"]),
        padding="causal",
        name="conv1d",
    )(inputs)
    x = tf.keras.layers.LayerNormalization(name="layer_norm")(x)
    x = tf.keras.layers.Activation("relu", name="relu")(x)
    x = tf.keras.layers.Dropout(float(settings["dropout"]), name="dropout")(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2, name="max_pool")(x)
    x = tf.keras.layers.LSTM(int(settings["lstm_units"]), name="lstm")(x)
    x = tf.keras.layers.Dense(int(settings["dense_units"]), activation="relu", name="dense")(x)
    outputs = tf.keras.layers.Dense(1, name="target")(x)
    model = tf.keras.Model(inputs, outputs, name="cnn_lstm")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=float(settings["learning_rate"])), loss="mse")
    return model


def train_cnn_lstm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_inner: np.ndarray,
    y_inner: np.ndarray,
    settings: dict,
    seed: int,
    y_mean: float,
    y_std: float,
    max_epochs: int = 100,
    patience: int = 10,
):
    """Selection-phase fit: train on the fitting segment, early-stop on the inner tail.

    Use this only to *choose* hyperparameters and the stopping epoch. ``x_train``
    must be the chronological fitting segment and ``x_inner`` the later inner
    validation tail; they must not overlap. The final fold model is then refit on
    the full permitted training data with :func:`fit_cnn_lstm_fixed`, so the inner
    tail is never used as both fitting data and the early-stopping validation set.

    The target is standardised with statistics taken from the fitting segment only,
    so the loss is well-conditioned; predictions are returned to ug/m3 by the
    caller. Returns ``(model, epochs_run, best_epoch)``.
    """
    import tensorflow as tf

    model = build_cnn_lstm((x_train.shape[1], x_train.shape[2]), settings, seed)
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True, min_delta=1e-5
    )
    history = model.fit(
        x_train,
        (y_train - y_mean) / y_std,
        validation_data=(x_inner, (y_inner - y_mean) / y_std),
        epochs=int(max_epochs),
        batch_size=int(settings["batch_size"]),
        verbose=0,
        shuffle=True,
        callbacks=[stop],
    )
    epochs_run = len(history.history["loss"])
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    return model, epochs_run, best_epoch


def fit_cnn_lstm_fixed(
    x_train: np.ndarray,
    y_train: np.ndarray,
    settings: dict,
    seed: int,
    y_mean: float,
    y_std: float,
    epochs: int,
):
    """Refit-phase fit: train on the permitted data for a *fixed* epoch count.

    No validation set is passed, so the examples used to choose the stopping epoch
    are never simultaneously fitted and validated. ``epochs`` is the stopping epoch
    frozen after the selection phase. Target standardisation uses statistics from
    ``y_train`` only. Returns the fitted model.
    """
    model = build_cnn_lstm((x_train.shape[1], x_train.shape[2]), settings, seed)
    model.fit(
        x_train,
        (y_train - y_mean) / y_std,
        epochs=int(epochs),
        batch_size=int(settings["batch_size"]),
        verbose=0,
        shuffle=True,
    )
    return model


def count_parameters(model) -> int:
    return int(sum(int(np.prod(w.shape)) for w in model.weights))


def persistence_predictions(x: np.ndarray, lag_index: int) -> np.ndarray:
    """Latest observed PM2.5 at the forecast origin (last step of the window)."""
    return np.asarray(x[:, -1, lag_index], dtype=float)


def seasonal_naive_predictions(x: np.ndarray, lag_index: int) -> np.ndarray:
    """PM2.5 observed ``period`` days before the target (first step of the window)."""
    return np.asarray(x[:, 0, lag_index], dtype=float)
