"""Final-submission analytical artefacts: explainability, ablation, sensitivity, optimism.

Everything here is derived from the *actual* saved data and folds, and nothing is
hand-edited. Two hard rules are enforced:

* feature importance is computed on **validation folds only** and never on the
  reserved holdout — it is an explanatory diagnostic and is not used to select any
  model, feature or hyperparameter;
* environmental feature families (AOD, meteorology, NO2, CO, O3) are **not**
  included in the predictive ablation, because their forecast-origin availability is
  undocumented; those ablation rows are recorded with a ``not_applicable`` status and
  a reason instead of a fabricated number.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import final_models as FM
from . import part2 as P2
from . import part2_data as data
from .artifacts import utc_now
from .metrics import regression_metrics
from .preprocessing import numeric_preprocessor
from .schemas import ABLATION, FEATURE_IMPORTANCE, LOCAL_ERROR_CASES, OPTIMISM, RANKING_STABILITY, SENSITIVITY

IMPORTANCE_MODELS = ["cnn_lstm"]
LINEAR_MODELS = []
SENSITIVITY_MODELS = []
ENVIRONMENTAL_GROUPS = ["AOD", "meteorology", "NO2", "CO", "O3"]


def _flatten(a) -> np.ndarray:
    return np.asarray(a, dtype=float).reshape(len(a), -1)


def _rmse(y, p) -> float:
    return regression_metrics(y, p)["rmse"]


def _temporal_setup(cfg, root):
    frame = data.load_clean(root)
    x, y, keys = data.prepare_sequences(frame, cfg)
    lag_idx = data.lag_index(cfg)
    folds = data.load_fold_definitions(root)["folds"]["folds_temporal"]["folds"]
    return x, y, keys, lag_idx, folds


def _fold_arrays(x, y, keys, fold):
    mask_train = data.mask_for_indices(keys, fold["train_indices"])
    mask_val = data.mask_for_indices(keys, fold["validation_indices"])
    fit_pos, inner_pos = data.chronological_inner_split(keys, mask_train)
    val_pos = np.flatnonzero(mask_val)
    return (x[fit_pos], y[fit_pos], x[inner_pos], y[inner_pos], x[val_pos], y[val_pos], fit_pos, val_pos)


# --------------------------------------------------------------------------- #
# permutation importance
# --------------------------------------------------------------------------- #
def _permutation_importance_flat(predict, flat_val, y_val, n_channels, lookback,
                                 n_repeats: int, seed: int):
    """Mean RMSE increase per input channel when that channel's column is permuted."""
    base = _rmse(y_val, predict(flat_val))
    rng = np.random.default_rng(seed)
    imp = np.zeros((n_repeats, n_channels), dtype=float)
    for r in range(n_repeats):
        order = rng.permutation(len(flat_val))
        for c in range(n_channels):
            cols = [t * n_channels + c for t in range(lookback)]
            permuted = flat_val.copy()
            permuted[:, cols] = flat_val[order][:, cols]
            imp[r, c] = _rmse(y_val, predict(permuted)) - base
    return imp.mean(axis=0), imp.std(axis=0, ddof=1) if n_repeats > 1 else np.zeros(n_channels)


def _cnn_channel_importance(model, prep, x_val, y_val, n_channels, n_repeats, seed,
                            y_mean=0.0, y_std=1.0):
    rng = np.random.default_rng(seed)
    base = _rmse(y_val, model.predict(prep.transform(x_val), verbose=0).ravel() * y_std + y_mean)
    imp = np.zeros((n_repeats, n_channels), dtype=float)
    for r in range(n_repeats):
        order = rng.permutation(len(x_val))
        for c in range(n_channels):
            permuted = np.array(x_val, dtype=float, copy=True)
            permuted[:, :, c] = permuted[order][:, :, c]
            pred = model.predict(prep.transform(permuted), verbose=0).ravel() * y_std + y_mean
            imp[r, c] = _rmse(y_val, pred) - base
    return imp.mean(axis=0), imp.std(axis=0, ddof=1) if n_repeats > 1 else np.zeros(n_channels)


def run_explainability(cfg, root, out_dir: Path, run_id: str, seed: int = 42,
                       n_repeats: int = 10, models=None) -> dict:
    models = models if models is not None else IMPORTANCE_MODELS
    if list(models) != ["cnn_lstm"]:
        raise ValueError("CNN-LSTM-only scope: explainability accepts only cnn_lstm.")
    x, y, keys, lag_idx, folds = _temporal_setup(cfg, root)
    lookback = x.shape[1]
    feature_names = data.feature_columns(cfg)
    n_channels = len(feature_names)
    locked_cnn = dict(cfg["model"]["cnn_lstm"])

    importance_rows, coef_rows = [], []
    for fold in folds:
        x_fit, y_fit, x_inner, y_inner, x_val, y_val, _fp, _vp = _fold_arrays(x, y, keys, fold)
        for model in models:
            if model == "cnn_lstm":
                x_train = np.concatenate([x_fit, x_inner], axis=0)
                y_train = np.concatenate([y_fit, y_inner], axis=0)
                pred, cnn_model, prep, info, _fs, _is = P2._cnn_fit_predict(
                    x_fit, y_fit, x_train, y_train, x_inner, y_inner, x_val,
                    locked_cnn, seed, int(cfg["model"]["cnn_lstm"]["epochs"]),
                    int(cfg["model"]["cnn_lstm"]["patience"]))
                mean, sd = _cnn_channel_importance(cnn_model, prep, x_val, y_val, n_channels,
                                                    n_repeats, seed, info["y_mean"], info["y_std"])
            elif model in FM.TABULAR_SEARCH_SPACE:
                pipe, _params = FM.select_and_fit(model, x_fit, y_fit, x_inner, y_inner, seed)
                mean, sd = _permutation_importance_flat(
                    pipe.predict, _flatten(x_val), y_val, n_channels, lookback, n_repeats, seed)
                if model in LINEAR_MODELS:
                    coef = np.asarray(pipe.named_steps["model"].coef_, dtype=float)
                    if coef.ndim > 1:
                        coef = coef.ravel()
                    coef = coef[: lookback * n_channels].reshape(lookback, n_channels)
                    std_coef = np.abs(coef).sum(axis=0)
                    for name, value in zip(feature_names, std_coef):
                        coef_rows.append({"run_id": run_id, "scheme": "temporal", "fold": fold["fold"],
                                          "model": model, "feature": name,
                                          "standardized_coefficient": float(value)})
            else:
                continue
            for name, m, s in zip(feature_names, mean, sd):
                importance_rows.append({
                    "run_id": run_id, "scheme": "temporal", "fold": fold["fold"], "model": model,
                    "feature": name, "importance_mean": float(m), "importance_sd": float(s),
                    "n_repeats": int(n_repeats), "n_samples": int(len(y_val)), "seed": int(seed),
                })

    importance = pd.DataFrame(importance_rows, columns=FEATURE_IMPORTANCE)
    importance.to_csv(out_dir / "feature_importance.csv", index=False, encoding="utf-8")
    if coef_rows:
        pd.DataFrame(coef_rows).to_csv(out_dir / "standardized_coefficients.csv", index=False, encoding="utf-8")

    stability = _ranking_stability(importance)
    stability.to_csv(out_dir / "ranking_stability.csv", index=False, encoding="utf-8")
    return {"feature_importance": importance, "ranking_stability": stability}


def _spearman(a: pd.Series, b: pd.Series) -> float:
    if len(a) < 2:
        return float("nan")
    ra, rb = a.rank(), b.rank()
    if ra.std(ddof=0) == 0 or rb.std(ddof=0) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _jaccard_top(a: pd.Series, b: pd.Series, k: int) -> float:
    ta, tb = set(a.nlargest(k).index), set(b.nlargest(k).index)
    if not ta and not tb:
        return float("nan")
    return float(len(ta & tb) / len(ta | tb))


def _ranking_stability(importance: pd.DataFrame) -> pd.DataFrame:
    if importance.empty:
        return pd.DataFrame(columns=RANKING_STABILITY)
    rows = []

    def _records(comp, scope_a, scope_b, left: pd.DataFrame, right: pd.DataFrame):
        common = sorted(set(left["feature"]) & set(right["feature"]))
        a = left.set_index("feature")["importance_mean"].reindex(common)
        b = right.set_index("feature")["importance_mean"].reindex(common)
        rows.append({
            "feature": "ALL", "comparison": comp, "scope_a": scope_a, "scope_b": scope_b,
            "n_common": len(common), "spearman_rho": _spearman(a, b),
            "jaccard_top3": _jaccard_top(a, b, 3), "jaccard_top5": _jaccard_top(a, b, 5),
            "notes": "importance ranking agreement (exploratory; validation folds only)",
        })

    # across folds, per model
    for model, chunk in importance.groupby("model"):
        fold_ids = sorted(chunk["fold"].unique())
        for i in range(len(fold_ids)):
            for j in range(i + 1, len(fold_ids)):
                left = chunk[chunk["fold"] == fold_ids[i]].groupby("feature")["importance_mean"].mean()
                right = chunk[chunk["fold"] == fold_ids[j]].groupby("feature")["importance_mean"].mean()
                _records("across_folds", f"{model}:fold{fold_ids[i]}", f"{model}:fold{fold_ids[j]}",
                         left.reset_index(), right.reset_index())
    # across models, averaged over folds
    by_model = {m: c.groupby("feature")["importance_mean"].mean().reset_index()
                for m, c in importance.groupby("model")}
    models = sorted(by_model)
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            _records("across_models", models[i], models[j], by_model[models[i]], by_model[models[j]])
    return pd.DataFrame(rows, columns=RANKING_STABILITY)


# --------------------------------------------------------------------------- #
# ablation
# --------------------------------------------------------------------------- #
def _score_fixed(cfg, model, x_fit, y_fit, x_val, y_val, seed, keep_channels=None,
                 target_log1p=False, add_indicator=True):
    if model != "cnn_lstm":
        raise ValueError("CNN-LSTM-only scope: ablation accepts only cnn_lstm.")
    x_fit = np.asarray(x_fit, dtype=float)
    x_val = np.asarray(x_val, dtype=float)
    if keep_channels is not None:
        x_fit, x_val = x_fit[:, :, keep_channels], x_val[:, :, keep_channels]
    n = len(x_fit)
    cut = max(1, int(n * 0.85))
    x_train, x_inner = x_fit[:cut], x_fit[cut:]
    y_train, y_inner = y_fit[:cut], y_fit[cut:]
    if len(x_inner) == 0:
        x_inner, y_inner = x_train[-1:], y_train[-1:]
        x_train, y_train = x_train[:-1], y_train[:-1]
    if target_log1p:
        y_train, y_inner = np.log1p(y_train), np.log1p(y_inner)
    settings = dict(cfg["model"]["cnn_lstm"])
    epochs = int(settings.get("epochs", 100))
    pred, *_ = P2._cnn_fit_predict(x_train, y_train, x_fit, np.log1p(y_fit) if target_log1p else y_fit,
                                   x_inner, y_inner, x_val, settings, seed, epochs,
                                   int(settings.get("patience", 10)), add_indicator=add_indicator)
    if target_log1p:
        pred = np.expm1(pred)
    return regression_metrics(y_val, pred)["rmse"]


def run_ablation(cfg, root, out_dir: Path, run_id: str, seed: int = 42, models=None) -> dict:
    models = models if models is not None else ["cnn_lstm"]
    if list(models) != ["cnn_lstm"]:
        raise ValueError("CNN-LSTM-only scope: ablation accepts only cnn_lstm.")
    x, y, keys, lag_idx, folds = _temporal_setup(cfg, root)
    feature_names = data.feature_columns(cfg)
    calendar_idx = [i for i, n in enumerate(feature_names) if "calendar" in n or n.endswith("sin") or n.endswith("cos")]
    rolling_idx = [i for i, n in enumerate(feature_names) if n.startswith("pm25_roll")]
    lag_idx_only = [i for i, n in enumerate(feature_names) if n == "pm25_lag1"]
    rows = []

    for model in models:
        for fold in folds:
            x_fit, y_fit, x_inner, y_inner, x_val, y_val, _fp, _vp = _fold_arrays(x, y, keys, fold)
            full = _score_fixed(cfg, model, x_fit, y_fit, x_val, y_val, seed)
            rows.append({"run_id": run_id, "ablation": "full", "kind": "reference", "model": model,
                         "scheme": "temporal", "fold": fold["fold"], "removed": "",
                         "rmse": full, "delta_rmse": 0.0, "status": "ok",
                         "notes": "full feature set, missingness indicators ON, raw target"})
            ablations = [
                ("drop_calendar", "feature_group", calendar_idx, "calendar sin/cos terms removed"),
                ("drop_rolling", "feature_group", rolling_idx, "gap-safe rolling means removed"),
                ("drop_origin_lag", "feature_group", lag_idx_only, "origin-day PM2.5 lag removed (history only)"),
            ]
            for name, kind, idx, note in ablations:
                if not idx:
                    continue
                keep = [i for i in range(len(feature_names)) if i not in set(idx)]
                try:
                    ablated = _score_fixed(cfg, model, x_fit, y_fit, x_val, y_val, seed, keep_channels=keep)
                    status, message = "ok", note
                except Exception as exc:  # noqa: BLE001
                    ablated, status, message = float("nan"), "failed", f"{note}; {exc}"
                rows.append({"run_id": run_id, "ablation": name, "kind": kind, "model": model,
                             "scheme": "temporal", "fold": fold["fold"], "removed": ",".join(
                                 feature_names[i] for i in idx),
                             "rmse": ablated, "delta_rmse": (ablated - full) if np.isfinite(ablated) else float("nan"),
                             "status": status, "notes": message})
            # preprocessing ablations
            no_ind = _score_fixed(cfg, model, x_fit, y_fit, x_val, y_val, seed, add_indicator=False)
            rows.append({"run_id": run_id, "ablation": "no_missingness_indicators", "kind": "preprocessing",
                         "model": model, "scheme": "temporal", "fold": fold["fold"], "removed": "indicator columns",
                         "rmse": no_ind, "delta_rmse": no_ind - full, "status": "ok",
                         "notes": "median imputation without missingness indicators"})
            logp = _score_fixed(cfg, model, x_fit, y_fit, x_val, y_val, seed, target_log1p=True)
            rows.append({"run_id": run_id, "ablation": "target_log1p", "kind": "preprocessing",
                         "model": model, "scheme": "temporal", "fold": fold["fold"], "removed": "raw target",
                         "rmse": logp, "delta_rmse": logp - full, "status": "ok",
                         "notes": "log1p target, evaluated back on the original ug/m3 scale"})
        # environmental groups: not applicable
        for group in ENVIRONMENTAL_GROUPS:
            rows.append({"run_id": run_id, "ablation": f"drop_{group.lower()}", "kind": "environmental",
                         "model": model, "scheme": "temporal", "fold": "", "removed": group,
                         "rmse": float("nan"), "delta_rmse": float("nan"), "status": "not_applicable",
                         "notes": f"{group} is excluded from the feature contract because forecast-origin "
                                  "availability is undocumented; it was never used, so it cannot be ablated"})
    ablation = pd.DataFrame(rows, columns=ABLATION)
    ablation.to_csv(out_dir / "ablation.csv", index=False, encoding="utf-8")
    return {"ablation": ablation}


# --------------------------------------------------------------------------- #
# training-size sensitivity
# --------------------------------------------------------------------------- #
def run_sensitivity(cfg, root, out_dir: Path, run_id: str, seed: int = 42,
                    models=None, fractions=(0.10, 0.25, 0.50, 0.75, 1.00),
                    include_cnn: bool = False, cnn_max_epochs: int = 30) -> dict:
    models = models if models is not None else []
    if models:
        raise ValueError("CNN-LSTM-only scope: sensitivity accepts only its CNN-LSTM path.")
    include_cnn = True
    x, y, keys, lag_idx, folds = _temporal_setup(cfg, root)
    locked_cnn = dict(cfg["model"]["cnn_lstm"])
    rows = []
    for fold in folds:
        x_fit, y_fit, x_inner, y_inner, x_val, y_val, _fp, _vp = _fold_arrays(x, y, keys, fold)
        order = np.argsort(pd.to_datetime(keys.iloc[_fp]["target_timestamp"]).to_numpy(), kind="stable")
        for fraction in fractions:
            k = max(30, int(round(len(x_fit) * fraction)))
            k = min(k, len(x_fit))
            sel = order[:k]
            xf, yf = x_fit[sel], y_fit[sel]
            if include_cnn:
                import time
                t0 = time.perf_counter()
                pred, _, _, _, _, _ = P2._cnn_fit_predict(
                    xf, yf, xf, yf, x_inner, y_inner, x_val, locked_cnn, seed,
                    cnn_max_epochs, 5)
                score = regression_metrics(y_val, pred)
                rows.append({"run_id": run_id, "model": "cnn_lstm", "scheme": "temporal", "fold": fold["fold"],
                             "train_fraction": float(fraction), "n_train": int(k), "rmse": score["rmse"],
                             "mae": score["mae"], "r2": score["r2"], "n_predictions": score["n_samples"],
                             "train_seconds": round(time.perf_counter() - t0, 4), "seed": seed,
                             "status": "ok"})
    sensitivity = pd.DataFrame(rows, columns=SENSITIVITY)
    sensitivity.to_csv(out_dir / "sensitivity.csv", index=False, encoding="utf-8")
    return {"sensitivity": sensitivity}


# --------------------------------------------------------------------------- #
# optimism gap and local error cases (derived from saved results)
# --------------------------------------------------------------------------- #
def run_optimism(out_dir: Path) -> pd.DataFrame:
    results = pd.read_csv(out_dir / "results.csv")
    rows = []
    for model, chunk in results.groupby("model"):
        t = chunk[chunk["scheme"] == "temporal"]
        s = chunk[chunk["scheme"] == "standard"]
        for metric in ("rmse", "mae", "r2"):
            if t.empty or s.empty:
                continue
            tm, sm = float(t[metric].mean()), float(s[metric].mean())
            rows.append({"model": model, "metric": metric, "temporal_mean": tm, "standard_mean": sm,
                         "optimism_gap": sm - tm, "temporal_n_folds": int(len(t)),
                         "standard_n_folds": int(len(s)),
                         "notes": "positive gap means random (diagnostic) folds look better than the "
                                  "temporal (primary) folds; random folds never drive selection"})
    optimism = pd.DataFrame(rows, columns=OPTIMISM)
    optimism.to_csv(out_dir / "optimism_gaps.csv", index=False, encoding="utf-8")
    return optimism


def run_local_cases(out_dir: Path, run_id: str, models=None, worst_day: bool = True) -> pd.DataFrame:
    path = out_dir / "predictions" / "development_predictions.csv"
    frame = pd.read_csv(path)
    frame = frame[frame["scheme"] == "temporal"].copy()
    if frame.empty:
        return pd.DataFrame(columns=LOCAL_ERROR_CASES)
    labels = [("low", 0, 10), ("medium", 10, 25), ("high", 25, 50), ("extreme", 50, np.inf)]
    models = models if models is not None else sorted(frame["model"].unique())
    rows = []
    for model in models:
        chunk = frame[frame["model"] == model].copy()
        chunk["residual"] = chunk["predicted"] - chunk["observed"]
        for name, lo, hi in labels:
            sub = chunk[(chunk["observed"] >= lo) & (chunk["observed"] < hi)]
            if sub.empty:
                rows.append({"run_id": run_id, "model": model, "case": f"pm25_{name}", "n_cases": 0,
                             "rmse": float("nan"), "mae": float("nan"), "mean_residual": float("nan"),
                             "min_observed": float("nan"), "max_observed": float("nan"),
                             "example_station": "", "example_target_date": ""})
                continue
            score = regression_metrics(sub["observed"], sub["predicted"])
            rows.append({"run_id": run_id, "model": model, "case": f"pm25_{name}", "n_cases": int(len(sub)),
                         "rmse": score["rmse"], "mae": score["mae"],
                         "mean_residual": float(sub["residual"].mean()),
                         "min_observed": float(sub["observed"].min()), "max_observed": float(sub["observed"].max()),
                         "example_station": str(sub.iloc[0]["station_id"]),
                         "example_target_date": str(sub.iloc[0]["target_date"])})
        if worst_day:
            chunk["abs_residual"] = chunk["residual"].abs()
            # largest-error day = the target date with the highest mean absolute error across stations
            by_day = chunk.groupby("target_date")["abs_residual"].mean().sort_values(ascending=False)
            if len(by_day):
                day = by_day.index[0]
                sub = chunk[chunk["target_date"] == day]
                score = regression_metrics(sub["observed"], sub["predicted"])
                rows.append({"run_id": run_id, "model": model, "case": "largest_error_day",
                             "n_cases": int(len(sub)), "rmse": score["rmse"], "mae": score["mae"],
                             "mean_residual": float(sub["residual"].mean()),
                             "min_observed": float(sub["observed"].min()),
                             "max_observed": float(sub["observed"].max()),
                             "example_station": str(sub.iloc[0]["station_id"]),
                             "example_target_date": str(day)})
    cases = pd.DataFrame(rows, columns=LOCAL_ERROR_CASES)
    cases.to_csv(out_dir / "local_error_cases.csv", index=False, encoding="utf-8")
    return cases


# --------------------------------------------------------------------------- #
# error-analysis tables (by time / station / season / PM2.5 level)
# --------------------------------------------------------------------------- #
def write_error_tables(out_dir: Path, scheme: str = "temporal") -> dict:
    """Write error breakdowns from the development predictions into ``tables/``."""
    from . import part2_eval as ev

    path = out_dir / "predictions" / "development_predictions.csv"
    if not path.is_file():
        return {}
    frame = pd.read_csv(path)
    frame = frame[frame["scheme"] == scheme].copy()
    if frame.empty:
        return {}
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    residual = ev.residual_tables(frame)
    residual["by_season"].to_csv(tables_dir / "development_by_season.csv", index=False, encoding="utf-8")
    residual["by_station"].to_csv(tables_dir / "development_by_station.csv", index=False, encoding="utf-8")
    residual["by_pm25_level"].to_csv(tables_dir / "development_by_pm25_level.csv", index=False, encoding="utf-8")
    ev.monthly_metrics(frame).to_csv(tables_dir / "development_monthly_metrics.csv", index=False, encoding="utf-8")
    written = {
        "by_season": str(tables_dir / "development_by_season.csv"),
        "by_station": str(tables_dir / "development_by_station.csv"),
        "by_pm25_level": str(tables_dir / "development_by_pm25_level.csv"),
        "monthly": str(tables_dir / "development_monthly_metrics.csv"),
    }
    return written


# --------------------------------------------------------------------------- #
# save the selected model(s) for reproducibility
# --------------------------------------------------------------------------- #
def save_selected_models(cfg, root, out_dir: Path, run_id: str, selected_model: str,
                         seed: int = 42, members=None) -> dict:
    """Persist the assigned CNN-LSTM, fitted on development data only.

    Nothing here touches the reserved holdout: the fit uses every development origin
    (the holdout indices are excluded by construction). Writes the fitted estimators
    and a ``selected_model_config.json`` that records the recipe, parameters, feature
    contract, data fingerprint and the exact reproduction command.
    """
    import joblib

    from .artifacts import utc_now

    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    frame = data.load_clean(root)
    x, y, keys = data.prepare_sequences(frame, cfg)
    holdout = data.load_fold_definitions(root)["holdout"]
    dev_mask = data.mask_for_indices(keys, holdout["development_indices"])
    fit_pos, inner_pos = data.chronological_inner_split(keys, dev_mask)
    x_fit, y_fit = x[fit_pos], y[fit_pos]
    x_inner, y_inner = x[inner_pos], y[inner_pos]
    if selected_model != "cnn_lstm" or (members is not None and list(members) != ["cnn_lstm"]):
        raise ValueError("CNN-LSTM-only scope: only cnn_lstm may be persisted.")
    locked_cnn = dict(cfg["model"]["cnn_lstm"])
    members = ["cnn_lstm"]

    config = {
        "run_id": run_id, "selected_at_utc": utc_now(), "selection_rule":
            "not applicable: cnn_lstm is the sole learned model in scope",
        "selected_model": selected_model, "members": list(members), "seed": int(seed),
        "target_unit": cfg["project"]["target_unit"], "feature_columns": data.feature_columns(cfg),
        "n_fit": int(len(fit_pos)), "n_inner": int(len(inner_pos)),
        "data_sha256": data.data_fingerprint(root / "data" / "processed" / "cleaned_daily.csv"),
        "recipe": "assigned CNN-LSTM; two-phase fit, development data only",
        "reproduce": "python -m pm25_project.cli final --config src/configs/project.yaml",
        "saved": [],
    }

    _pred, cnn_model, prep, info, _fs, _is = P2._cnn_fit_predict(
        x_fit, y_fit, x[fit_pos.tolist() + inner_pos.tolist()], y[fit_pos.tolist() + inner_pos.tolist()],
        x_inner, y_inner, x_inner, locked_cnn, seed,
        int(locked_cnn["epochs"]), int(locked_cnn["patience"]))
    keras_path = model_dir / "cnn_lstm_selected.keras"
    cnn_model.save(keras_path)
    prep_path = model_dir / "cnn_lstm_sequence_preprocessor.joblib"
    joblib.dump(prep, prep_path)
    config["saved"].append({"model": "cnn_lstm", "file": keras_path.name,
                            "preprocessor": prep_path.name, "info": info})

    (model_dir / "selected_model_config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8")
    return config
