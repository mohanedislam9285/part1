"""Part 2 data preparation: origin-safe sequences, fold masks and inner splits.

Everything here reuses the Part 1 contracts unchanged:

* features come from :func:`pm25_project.features.build_origin_features`
  (calendar terms known in advance, the origin-day PM2.5 lag and gap-safe
  trailing rolling means);
* windows come from :func:`pm25_project.sequences.make_sequences`, which never
  bridges a station boundary or a missing day and always labels day ``t + 1``;
* fold membership is decided by the target row index, so the saved fold JSON in
  ``folds/`` is reused exactly as written.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_origin_features
from .sequences import make_sequences


def feature_columns(cfg: dict) -> list[str]:
    """Ordered model-input channels declared by the feature contract."""
    cols = list(cfg["features"].get("calendar", []))
    if cfg["features"].get("include_target_lags", True):
        cols.append("pm25_lag1")
    if cfg["features"].get("include_past_rolling", True):
        cols += [f"pm25_roll{w}_mean" for w in cfg["features"].get("rolling_windows_days", [])]
    return list(dict.fromkeys(cols))


def lag_index(cfg: dict) -> int:
    """Position of the origin-day PM2.5 lag inside the feature vector."""
    return feature_columns(cfg).index("pm25_lag1")


def load_clean(root: Path) -> pd.DataFrame:
    path = root / "data" / "processed" / "cleaned_daily.csv"
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


def prepare_sequences(frame: pd.DataFrame, cfg: dict):
    """Return ``(x, y, keys)`` for the configured lookback and one-day horizon."""
    lookback = int(cfg["project"]["lookback_candidates_days"][0])
    features = build_origin_features(frame, cfg)
    x, y, keys = make_sequences(features, feature_columns(cfg), lookback=lookback, horizon=1)
    keys = keys.reset_index(drop=True)
    return x, y, keys


def load_fold_definitions(root: Path) -> dict:
    """Load the saved temporal/spatial/diagnostic folds and the reserved holdout."""
    folds = {}
    for name in ("folds_temporal", "folds_spatial", "folds_standard"):
        folds[name] = json.loads((root / "folds" / f"{name}.json").read_text(encoding="utf-8"))
    holdout = json.loads((root / "results" / "future_holdout.json").read_text(encoding="utf-8"))
    return {"folds": folds, "holdout": holdout}


def mask_for_indices(keys: pd.DataFrame, indices) -> np.ndarray:
    """Boolean mask selecting sequences whose *target* row is inside ``indices``."""
    target_rows = keys["target_row"].astype("int64").to_numpy()
    return np.isin(target_rows, np.asarray(list(indices), dtype="int64"))


def chronological_inner_split(keys: pd.DataFrame, mask: np.ndarray, val_fraction: float = 0.15,
                              min_inner: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Split masked training sequences chronologically into (fit, inner-validation).

    The inner segment is the latest tail of the training targets, used only for
    early stopping and hyperparameter selection. Returns positional indices.
    """
    positions = np.flatnonzero(mask)
    order = np.argsort(keys["target_timestamp"].to_numpy()[positions], kind="stable")
    positions = positions[order]
    n_inner = max(min_inner, int(round(len(positions) * val_fraction)))
    n_inner = min(n_inner, max(1, len(positions) - 1))
    cut = len(positions) - n_inner
    if cut < 1:
        return positions, positions
    return positions[:cut], positions[cut:]


def data_fingerprint(path: Path) -> str:
    """SHA-256 of a data artifact (used for the experiments log)."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def config_fingerprint(cfg: dict) -> str:
    """Deterministic SHA-256 of the resolved project configuration."""
    payload = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def fold_summary(keys: pd.DataFrame, mask_train: np.ndarray, mask_val: np.ndarray) -> dict:
    """Compact, verifiable description of a fold's eligible examples."""
    def _span(selection: np.ndarray) -> tuple[str, str]:
        stamp = keys["target_timestamp"].to_numpy()[selection]
        if not len(stamp):
            return ("", "")
        return (str(pd.Timestamp(stamp.min())), str(pd.Timestamp(stamp.max())))

    tr_start, tr_end = _span(mask_train)
    va_start, va_end = _span(mask_val)
    return {
        "n_train": int(mask_train.sum()),
        "n_val": int(mask_val.sum()),
        "train_stations": int(keys.loc[mask_train, "station_id"].nunique()),
        "val_stations": int(keys.loc[mask_val, "station_id"].nunique()),
        "train_target_min": tr_start,
        "train_target_max": tr_end,
        "val_target_min": va_start,
        "val_target_max": va_end,
    }
