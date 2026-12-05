"""CNN-LSTM fit and selection helpers shared by the Part 2 final pipeline.

This module holds the model-facing primitives used by
:mod:`pm25_project.final_pipeline` and :mod:`pm25_project.final_analysis`:

* the two-phase CNN-LSTM fit (tune and freeze the stopping epoch, then refit on the
  full permitted training data with no validation set);
* the bounded hyperparameter search over ``CNN_LSTM_SEARCH_SPACE``;
* small timing/version helpers recorded in ``experiments.csv``.

The CNN-LSTM is the only learned model in scope, so nothing here trains, scores or
stores any other estimator, ensemble or learned baseline.
"""

from __future__ import annotations

import json
import platform
import time

import numpy as np
import pandas as pd

from . import models as M
from .metrics import regression_metrics
from .preprocessing import SequencePreprocessor


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _cnn_grid() -> list[dict]:
    import itertools

    names = list(M.CNN_LSTM_SEARCH_SPACE)
    return [dict(zip(names, values)) for values in itertools.product(*(M.CNN_LSTM_SEARCH_SPACE[n] for n in names))]


def _params_key(settings: dict) -> str:
    return json.dumps({k: settings[k] for k in sorted(settings)}, sort_keys=True)


def _per_1k_ms(seconds: float, n: int) -> float:
    return float(seconds * 1000.0 * 1000.0 / n) if n else float("nan")


def _hardware() -> str:
    return f"{platform.machine()} / {platform.processor() or 'unknown'} / {platform.system()} {platform.release()}"


def _versions() -> dict:
    """Library versions recorded in ``experiments.csv`` (keys match the schema)."""
    import sklearn

    versions = {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__}
    try:
        import tensorflow as tf

        versions["tensorflow"] = tf.__version__
    except Exception:  # TensorFlow is optional for import-only contexts (e.g. static checks)
        versions["tensorflow"] = ""
    return versions


def _clear_keras():
    import tensorflow as tf

    tf.keras.backend.clear_session()


# --------------------------------------------------------------------------- #
# CNN-LSTM fit / selection
# --------------------------------------------------------------------------- #
def _cnn_fit_predict(x_fit, y_fit, x_train, y_train, x_inner, y_inner, x_val,
                     settings, seed, max_epochs, patience, fixed_epochs=None,
                     add_indicator=True):
    """Two-phase CNN-LSTM fit that keeps fitting and inner validation disjoint.

    * ``x_fit`` / ``y_fit`` are the chronological *fitting segment* of the permitted
      training data; ``x_inner`` / ``y_inner`` are its later inner validation tail.
    * ``x_train`` / ``y_train`` are the *full* permitted training data
      (fitting segment + inner tail).

    Phase A (only when ``fixed_epochs`` is ``None``) fits on the fitting segment and
    early-stops on the inner tail to choose the stopping epoch; its preprocessing is
    fit on the fitting segment only. Phase B refits the model on the full permitted
    training data for a *fixed* epoch count with no validation set, so the inner tail
    is never simultaneously fitted and validated. Preprocessing for the refit is fit
    on the full permitted training data. Predictions are returned on the ug/m3 scale.
    """
    fit_start = time.perf_counter()
    if fixed_epochs is None:
        prep_sel = SequencePreprocessor(add_indicator=add_indicator).fit(x_fit)
        sel_mean, sel_std = float(np.mean(y_fit)), float(np.std(y_fit)) or 1.0
        _clear_keras()
        _, epochs_run, best_epoch = M.train_cnn_lstm(
            prep_sel.transform(x_fit), y_fit, prep_sel.transform(x_inner), y_inner,
            settings, seed, sel_mean, sel_std, max_epochs=max_epochs, patience=patience
        )
        epochs_fixed = int(best_epoch)
    else:
        epochs_fixed = int(fixed_epochs)
        epochs_run = best_epoch = epochs_fixed

    prep = SequencePreprocessor(add_indicator=add_indicator).fit(x_train)
    y_mean, y_std = float(np.mean(y_train)), float(np.std(y_train)) or 1.0
    _clear_keras()
    model = M.fit_cnn_lstm_fixed(prep.transform(x_train), y_train, settings, seed,
                                 y_mean, y_std, epochs_fixed)
    fit_seconds = time.perf_counter() - fit_start
    infer_start = time.perf_counter()
    pred = np.asarray(model.predict(prep.transform(x_val), verbose=0), dtype=float).ravel() * y_std + y_mean
    infer_seconds = time.perf_counter() - infer_start
    info = {"settings": dict(settings), "epochs_run": epochs_run, "best_epoch": best_epoch,
            "epochs_fixed": epochs_fixed, "n_parameters": M.count_parameters(model),
            "y_mean": y_mean, "y_std": y_std}
    return pred, model, prep, info, fit_seconds, infer_seconds


def _select_cnn_settings(x_fit, y_fit, x_inner, y_inner, seed, max_epochs, patience):
    """Tune the CNN-LSTM on the fitting segment, validating on the inner tail only.

    Every candidate is trained on ``x_fit`` and early-stopped on ``x_inner``; the
    preprocessing used here is fit on ``x_fit`` alone. Returns the selected settings,
    the per-candidate trials, and the frozen stopping epoch of the winner.
    """
    prep = SequencePreprocessor().fit(x_fit)
    xtr, xin = prep.transform(x_fit), prep.transform(x_inner)
    y_mean, y_std = float(np.mean(y_fit)), float(np.std(y_fit)) or 1.0
    trials, best = [], None
    for candidate in _cnn_grid():
        _clear_keras()
        start = time.perf_counter()
        model, epochs_run, best_epoch = M.train_cnn_lstm(
            xtr, y_fit, xin, y_inner, candidate, seed, y_mean, y_std,
            max_epochs=max_epochs, patience=patience)
        pred = np.asarray(model.predict(xin, verbose=0), dtype=float).ravel() * y_std + y_mean
        rmse = regression_metrics(y_inner, pred)["rmse"]
        trials.append({"trial_id": _params_key(candidate), "settings": dict(candidate),
                       "inner_rmse": rmse, "seconds": time.perf_counter() - start, "selected": 0,
                       "epochs_run": int(epochs_run), "best_epoch": int(best_epoch)})
        if best is None or rmse < best["inner_rmse"]:
            best = {"inner_rmse": rmse, "settings": dict(candidate), "best_epoch": int(best_epoch)}
    for trial in trials:
        trial["selected"] = int(trial["trial_id"] == _params_key(best["settings"]))
    _clear_keras()
    return best["settings"], trials, {"inner_rmse": best["inner_rmse"], "best_epoch": best["best_epoch"]}
