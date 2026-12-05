"""Final submission pipeline: train and evaluate the assigned CNN-LSTM only.

This is the only Part 2 modelling entry point. It writes to a dedicated directory
(``results/part_2_cnn_lstm_only/`` by default) that contains only the assigned
CNN-LSTM; no other estimator, ensemble or learned baseline is trained or scored.

It reuses, unchanged, the Part 1 data contract and the saved fold definitions, and
it reuses the two-phase CNN-LSTM fit and the block-bootstrap uncertainty helpers
from :mod:`pm25_project.part2` / :mod:`pm25_project.part2_eval`. What it adds:

* CNN-LSTM fold metrics, predictions, hyperparameter trials, and diagnostics;
* a ``model_capabilities.csv`` that records the assigned model scope explicitly.

The reserved holdout is **never** evaluated by this command. It was already accessed
earlier in the project, so the pipeline refuses to re-evaluate it; a separate,
explicitly-gated path would be required and is intentionally absent here.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import final_models as FM
from . import part2 as P2
from . import part2_data as data
from . import part2_eval as ev
from .artifacts import utc_now
from .metrics import regression_metrics
from .schemas import EXPERIMENTS, HYPERPARAMETERS, MODEL_CAPABILITIES, PREDICTIONS, RESULTS

FINAL_BASE_DIR = ("results", "part_2_cnn_lstm_only")

SCHEMES = [
    ("temporal", "primary_selection"),
    ("spatial", "secondary_grouped"),
    ("standard", "diagnostic_only"),
]


def _capabilities() -> pd.DataFrame:
    return pd.DataFrame([{
        "family": "assigned_model", "models": "cnn_lstm", "status": "ran",
        "evidence": "CNN-LSTM is the sole learned model in this group-scoped Part 2 run.",
    }], columns=MODEL_CAPABILITIES)


def _run_fold_extended(scheme, role, fold_id, x, y, keys, mask_train, mask_val, run_id,
                       lag_idx, seed, locked_cnn, tune_cnn, max_epochs, patience, models):
    train_pos, val_pos = np.flatnonzero(mask_train), np.flatnonzero(mask_val)
    fit_pos, inner_pos = data.chronological_inner_split(keys, mask_train)
    x_train, y_train = x[train_pos], y[train_pos]
    x_val, y_val = x[val_pos], y[val_pos]
    x_fit, y_fit = x[fit_pos], y[fit_pos]
    x_inner, y_inner = x[inner_pos], y[inner_pos]
    station_fit = keys["station_id"].to_numpy()[fit_pos]
    station_val = keys["station_id"].to_numpy()[val_pos]

    results, predictions, trials = [], [], []
    for model_name in models:
        if model_name != "cnn_lstm":
            raise ValueError(f"Only the assigned cnn_lstm model is in scope; received {model_name!r}")
        model_start = time.perf_counter()
        per_fold_trials, extra = [], {}
        if tune_cnn:
            settings, per_fold_trials, choice = P2._select_cnn_settings(
                x_fit, y_fit, x_inner, y_inner, seed, max_epochs, patience)
            fixed_epochs = int(choice["best_epoch"])
        else:
            settings = dict(locked_cnn)
            fixed_epochs = None
        pred, _, _, extra, _, infer_seconds = P2._cnn_fit_predict(
            x_fit, y_fit, x_train, y_train, x_inner, y_inner, x_val,
            settings, seed, max_epochs, patience, fixed_epochs=fixed_epochs)
        fit_seconds = time.perf_counter() - model_start

        train_seconds = time.perf_counter() - model_start
        score = regression_metrics(y_val, pred)
        results.append({
            "run_id": run_id, "scheme": scheme, "scheme_role": role, "fold": fold_id,
            "model": model_name, "rmse": score["rmse"], "mae": score["mae"], "r2": score["r2"],
            "n_predictions": score["n_samples"], "train_seconds": round(train_seconds, 4),
            "inference_seconds": round(infer_seconds, 6),
            "inference_per_1k_ms": round(P2._per_1k_ms(infer_seconds, score["n_samples"]), 3),
            "config_id": run_id, "seed": seed, "status": "ok",
        })
        target = keys.iloc[val_pos]
        predictions.append(pd.DataFrame({
            "run_id": run_id, "scheme": scheme, "fold": fold_id, "model": model_name,
            "station_id": target["station_id"].to_numpy(),
            "origin_date": pd.to_datetime(target["origin_timestamp"]).astype(str),
            "target_date": pd.to_datetime(target["target_timestamp"]).astype(str),
            "observed": np.asarray(y_val, dtype=float), "predicted": np.asarray(pred, dtype=float),
            "split": "validation",
        }))
        for trial in per_fold_trials:
            trials.append({
                "run_id": run_id, "model": model_name, "scheme": scheme, "fold": fold_id,
                "trial_id": trial.get("trial_id", P2._params_key(trial["settings"])),
                "param_set": P2._params_key(trial["settings"]),
                "n_trials_in_search": len(per_fold_trials),
                "selection_metric": "inner_rmse", "selection_value": trial["inner_rmse"],
                "selected": int(trial.get("selected", 0)), "n_train": int(len(fit_pos)),
                "n_inner_val": int(len(inner_pos)),
                "train_seconds": round(trial.get("seconds", 0.0), 3), "seed": seed, "status": "ok",
            })
    return results, predictions, trials


def run_final(cfg: dict, root: Path, out_root: Path | None = None, max_epochs: int = 100,
              patience: int = 10, models: list[str] | None = None,
              schemes: list[tuple[str, str]] | None = None) -> dict:
    roster = list(models) if models else list(FM.MODEL_ROSTER)
    if roster != ["cnn_lstm"]:
        raise ValueError("This project scope permits only the assigned CNN-LSTM model in Part 2.")
    started = time.perf_counter()
    out_dir = out_root or (root / FINAL_BASE_DIR[0] / FINAL_BASE_DIR[1])
    for sub in ("predictions", "figures", "models", "tables"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    seed = int(cfg["project"]["seed"])
    stamp = utc_now()[:19].replace(":", "").replace("-", "").replace("T", "")
    run_id = f"final-{stamp}-seed{seed}"
    data_sha = data.data_fingerprint(root / "data" / "processed" / "cleaned_daily.csv")
    config_sha = data.config_fingerprint({k: v for k, v in cfg.items() if not k.startswith("_")})

    frame = data.load_clean(root)
    x, y, keys = data.prepare_sequences(frame, cfg)
    lag_idx = data.lag_index(cfg)
    definitions = data.load_fold_definitions(root)
    fold_sets = definitions["folds"]

    scheme_defs = schemes if schemes is not None else SCHEMES
    locked_cnn = dict(cfg["model"]["cnn_lstm"])

    all_results, all_preds, all_trials, experiment_rows = [], [], [], []
    for scheme, role in scheme_defs:
        scheme_start = time.perf_counter()
        folds = fold_sets[f"folds_{scheme}"]["folds"]
        tune = scheme == "temporal"
        print(f"[final] scheme={scheme} ({role}) folds={len(folds)} tune_cnn={tune}", flush=True)
        scheme_results, scheme_preds = [], []
        for fold in folds:
            mask_train = data.mask_for_indices(keys, fold["train_indices"])
            mask_val = data.mask_for_indices(keys, fold["validation_indices"])
            if (mask_train & mask_val).any():
                raise AssertionError(f"{scheme} fold {fold['fold']} shares sequences across partitions")
            res, preds, trials = _run_fold_extended(
                scheme, role, fold["fold"], x, y, keys, mask_train, mask_val, run_id,
                lag_idx, seed, locked_cnn, tune, max_epochs, patience, roster)
            all_results += res
            all_preds += preds
            all_trials += trials
            scheme_results += res
            scheme_preds += preds
            print(f"[final]   fold {fold['fold']} done in {time.perf_counter() - scheme_start:6.1f}s "
                  f"(n_val={res[0]['n_predictions']})", flush=True)
        experiment_rows.append({
            "run_id": run_id, "run_date_utc": utc_now(), "python": platform.python_version(),
            "platform": platform.platform(), "hardware": P2._hardware(), **P2._versions(),
            "model": "all", "scheme": scheme, "seeds": str(seed), "data_sha256": data_sha,
            "config_sha256": config_sha, "folds": ",".join(str(f["fold"]) for f in folds),
            "runtime_seconds": round(time.perf_counter() - scheme_start, 2), "status": "ok", "notes": role,
        })

    results_df = pd.DataFrame(all_results, columns=RESULTS)
    predictions_df = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame(columns=PREDICTIONS)
    trials_df = pd.DataFrame(all_trials, columns=HYPERPARAMETERS)

    summary = ev.summarize_folds(results_df)
    selected_model = "cnn_lstm"

    results_df.to_csv(out_dir / "results.csv", index=False, encoding="utf-8")
    predictions_df.to_csv(out_dir / "predictions" / "development_predictions.csv", index=False, encoding="utf-8")
    trials_df.to_csv(out_dir / "hyperparameters.csv", index=False, encoding="utf-8")
    pd.DataFrame(experiment_rows, columns=EXPERIMENTS).to_csv(out_dir / "experiments.csv", index=False, encoding="utf-8")
    summary.to_csv(out_dir / "model_comparison_summary.csv", index=False, encoding="utf-8")
    ev.comparisons_table(results_df).to_csv(out_dir / "comparisons.csv", index=False, encoding="utf-8")
    _capabilities().to_csv(out_dir / "model_capabilities.csv", index=False, encoding="utf-8")
    _write_search_space(out_dir)

    manifest = {
        "run_id": run_id, "revision": "cnn-lstm-only-submission", "selected_model": selected_model,
        "assigned_primary_model": "cnn_lstm",
        "selection_rule": "not applicable: CNN-LSTM is the sole learned model in scope",
        "primary_scheme": "temporal", "secondary_scheme": "spatial",
        "diagnostic_scheme": "standard", "seed": seed,
        "data_sha256": data_sha, "config_sha256": config_sha, "locked_cnn_lstm": locked_cnn,
        "n_result_rows": int(len(results_df)), "models": sorted(results_df["model"].unique().tolist()),
        "schemes": sorted(results_df["scheme"].unique().tolist()),
        "lookback_days": int(cfg["project"]["lookback_candidates_days"][0]),
        "feature_columns": data.feature_columns(cfg), "target_unit": cfg["project"]["target_unit"],
        "statistics": {
            "bootstrap": {"method": ev.BOOTSTRAP_METHOD, "unit": ev.BOOTSTRAP_UNIT,
                          "n_resamples": ev.BOOTSTRAP_RESAMPLES, "seed": ev.BOOTSTRAP_SEED},
            "note": "No between-model p-values are reported because this group's scope contains one learned model.",
        },
        "holdout_evaluated": False,
        "holdout_previous_access": True,
        "holdout_note": (
            "The reserved holdout was accessed earlier in the project. This CNN-LSTM-only run "
            "neither evaluates nor reports it: there is no --allow-holdout path here and no "
            "holdout number appears in these artifacts. No model, feature, threshold or epoch "
            "was chosen from it. Because the holdout was already accessed, no genuinely "
            "untouched future test remains."
        ),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "run_id": run_id, "out_dir": str(out_dir), "selected_model": selected_model,
        "locked_cnn_lstm": locked_cnn, "results": results_df, "predictions": predictions_df,
        "summary": summary, "trials": trials_df, "manifest": manifest,
        "total_runtime_seconds": round(time.perf_counter() - started, 2),
    }


def _write_search_space(out_dir: Path) -> None:
    rows = [{"model": "cnn_lstm", "parameter": k, "values_tried": json.dumps(v)}
            for k, v in P2.M.CNN_LSTM_SEARCH_SPACE.items()]
    pd.DataFrame(rows).to_csv(out_dir / "search_space.csv", index=False, encoding="utf-8")


def run_submission(cfg: dict, root: Path, out_root: Path | None = None, max_epochs: int = 100,
                   patience: int = 10, models: list[str] | None = None,
                   schemes: list[tuple[str, str]] | None = None, importance_repeats: int = 10,
                   sensitivity_cnn: bool = False, make_report: bool = True) -> dict:
    """Run the final pipeline, then the analyses, then (optionally) the report + slides."""
    from . import final_analysis as FA

    if models is not None and list(models) != ["cnn_lstm"]:
        raise ValueError("Only cnn_lstm is in scope for this group's Part 2 submission.")
    artifacts = run_final(cfg, root, out_root=out_root, max_epochs=max_epochs, patience=patience,
                          models=["cnn_lstm"], schemes=schemes)
    out_dir = Path(artifacts["out_dir"])
    run_id = artifacts["run_id"]
    seed = int(cfg["project"]["seed"])

    print("[final] explainability (permutation importance on validation folds) ...", flush=True)
    artifacts["explainability"] = FA.run_explainability(cfg, root, out_dir, run_id, seed=seed,
                                                        n_repeats=importance_repeats)
    print("[final] ablation study ...", flush=True)
    artifacts["ablation"] = FA.run_ablation(cfg, root, out_dir, run_id, seed=seed,
                                             models=["cnn_lstm"])
    print("[final] training-size sensitivity ...", flush=True)
    artifacts["sensitivity"] = FA.run_sensitivity(cfg, root, out_dir, run_id, seed=seed,
                                                  include_cnn=True)
    print("[final] optimism gaps + local error cases ...", flush=True)
    artifacts["optimism"] = FA.run_optimism(out_dir)
    artifacts["local_cases"] = FA.run_local_cases(out_dir, run_id, models=["cnn_lstm"])
    print("[final] error tables + selected-model artefacts ...", flush=True)
    artifacts["error_tables"] = FA.write_error_tables(out_dir)
    artifacts["selected_model_files"] = FA.save_selected_models(
        cfg, root, out_dir, run_id, artifacts["selected_model"], seed=seed)

    if make_report:
        try:
            from . import final_report as FR
        except ImportError:  # report/deck builder is not part of the submission
            FR = None
        if FR is not None:
            print("[final] rendering report PDF + slides ...", flush=True)
            artifacts["report"] = str(FR.write_reports(out_dir))
    return artifacts
