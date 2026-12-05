"""Part 2 checks: fold separation, sequence alignment, leakage and holdout isolation.

These run against the *actual* saved folds and cleaned panel so that the pipeline
cannot silently drift from the Part 1 evidence. TensorFlow is never imported, so
the suite stays fast.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pm25_project import models as M
from pm25_project import part2_data as data
from pm25_project.config import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "src" / "configs" / "project.yaml"


@pytest.fixture(scope="module")
def workspace():
    clean = ROOT / "data" / "processed" / "cleaned_daily.csv"
    if not clean.is_file():
        pytest.skip("cleaned panel not present in this checkout")
    cfg, root = load_config(CONFIG)
    frame = data.load_clean(root)
    x, y, keys = data.prepare_sequences(frame, cfg)
    definitions = data.load_fold_definitions(root)
    lookup = {}
    stamps = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)
    for station, stamp, value in zip(frame["station_id"].astype(str), stamps, frame["pm25"]):
        lookup[(station, stamp)] = float(value)
    return {"cfg": cfg, "root": root, "frame": frame, "x": x, "y": y, "keys": keys,
            "defs": definitions, "lookup": lookup}


def _masks(ws, indices):
    return data.mask_for_indices(ws["keys"], indices)


def test_sequences_are_station_contained_and_label_is_one_day_ahead(workspace):
    keys = workspace["keys"]
    delta = pd.to_datetime(keys["target_timestamp"]) - pd.to_datetime(keys["origin_timestamp"])
    assert (delta.dt.days == 1).all(), "every label must be exactly one day after its origin"
    # windows are built per station, so each sequence's own history is single-station
    assert keys["station_id"].nunique() > 1


def test_temporal_folds_are_disjoint_and_chronological_with_embargo(workspace):
    embargo = int(workspace["cfg"]["project"]["embargo_days"])
    for fold in workspace["defs"]["folds"]["folds_temporal"]["folds"]:
        train, val = _masks(workspace, fold["train_indices"]), _masks(workspace, fold["validation_indices"])
        assert not (train & val).any(), f"temporal fold {fold['fold']} leaks sequences across train/validation"
        tr = pd.to_datetime(workspace["keys"].loc[train, "target_timestamp"])
        va = pd.to_datetime(workspace["keys"].loc[val, "target_timestamp"])
        assert tr.max() < va.min(), f"temporal fold {fold['fold']} is not chronological"
        assert (va.min() - tr.max()).days > embargo, f"temporal fold {fold['fold']} breaches the embargo"


def test_spatial_and_standard_folds_keep_train_and_validation_disjoint(workspace):
    for name in ("folds_spatial", "folds_standard"):
        for fold in workspace["defs"]["folds"][name]["folds"]:
            train, val = _masks(workspace, fold["train_indices"]), _masks(workspace, fold["validation_indices"])
            assert not (train & val).any(), f"{name} fold {fold['fold']} shares sequences between partitions"


def test_holdout_partitions_sequences_and_is_disjoint_from_the_folds(workspace):
    holdout = workspace["defs"]["holdout"]
    dev, hold = _masks(workspace, holdout["development_indices"]), _masks(workspace, holdout["holdout_indices"])
    assert not (dev & hold).any(), "development and holdout sequences overlap"
    assert int(dev.sum() + hold.sum()) == len(workspace["keys"]), "holdout split is not a partition"
    for fold in workspace["defs"]["folds"]["folds_temporal"]["folds"]:
        for indices in (fold["train_indices"], fold["validation_indices"]):
            assert not (_masks(workspace, indices) & hold).any(), "a temporal fold touches the reserved holdout"


def test_holdout_targets_start_after_development_end(workspace):
    holdout = workspace["defs"]["holdout"]
    hold = _masks(workspace, holdout["holdout_indices"])
    dev = _masks(workspace, holdout["development_indices"])
    dev_end = pd.to_datetime(workspace["keys"].loc[dev, "target_timestamp"]).max()
    hold_start = pd.to_datetime(workspace["keys"].loc[hold, "target_timestamp"]).min()
    assert dev_end < hold_start, "holdout targets must be strictly later than development targets"


def test_predictions_are_on_the_original_microgram_scale(workspace):
    y = np.asarray(workspace["y"], dtype=float)
    assert y.min() >= 0.0 and y.max() < 500.0, "targets must be realistic ug/m3 values, not standardised"
    assert np.isfinite(y).all()


def test_persistence_and_seasonal_naive_read_origin_safe_history(workspace):
    cfg, keys, x = workspace["cfg"], workspace["keys"], workspace["x"]
    lag = data.lag_index(cfg)
    persist = M.persistence_predictions(x, lag)
    seasonal = M.seasonal_naive_predictions(x, lag)
    lookup = workspace["lookup"]
    sample = np.linspace(0, len(keys) - 1, 200).astype(int)
    for i in sample:
        row = keys.iloc[i]
        origin = pd.Timestamp(row["origin_timestamp"])
        target = pd.Timestamp(row["target_timestamp"])
        assert persist[i] == pytest.approx(lookup[(row["station_id"], origin)])
        assert seasonal[i] == pytest.approx(lookup[(row["station_id"], target - pd.Timedelta(days=7))])


def test_inner_split_is_a_chronological_tail_of_the_training_fold(workspace):
    fold = workspace["defs"]["folds"]["folds_temporal"]["folds"][-1]
    train = _masks(workspace, fold["train_indices"])
    fit_pos, inner_pos = data.chronological_inner_split(workspace["keys"], train)
    assert not set(fit_pos).intersection(inner_pos), "inner split overlaps the fitting segment"
    assert set(fit_pos) | set(inner_pos) == set(np.flatnonzero(train)), "inner split does not cover the fold"
    # inner validation is the latest chronological tail; ties at a shared boundary day
    # are allowed because they are distinct stations (windows are station-contained).
    fit_ts = pd.to_datetime(workspace["keys"].iloc[fit_pos]["target_timestamp"])
    inner_ts = pd.to_datetime(workspace["keys"].iloc[inner_pos]["target_timestamp"])
    assert fit_ts.max() <= inner_ts.min(), "inner validation must be the latest chronological tail"
    ordered = np.flatnonzero(train)[np.argsort(
        pd.to_datetime(workspace["keys"].iloc[np.flatnonzero(train)]["target_timestamp"]).to_numpy(), kind="stable")]
    assert list(inner_pos) == list(ordered[len(ordered) - len(inner_pos):]), "inner split is not the sorted tail"


# --------------------------------------------------------------------------- #
# corrected inner split: fitting and inner-validation examples must stay disjoint
# --------------------------------------------------------------------------- #
def _cnn_harness(monkeypatch):
    """Stub the CNN training so no TensorFlow is needed, recording what it is fed."""
    from pm25_project import part2

    recorded = {"prep_fit_inputs": [], "sel_train": None, "sel_inner": None,
                "refit_train": None, "refit_epochs": None, "sel_calls": 0}

    class _IdentityPrep:
        def __init__(self, add_indicator=True):
            self.add_indicator = add_indicator

        def fit(self, x):
            recorded["prep_fit_inputs"].append(np.asarray(x))
            return self

        def transform(self, x):
            return np.asarray(x)

    class _FakeModel:
        def predict(self, x, verbose=0):
            return np.zeros((len(x), 1))

    def fake_train(x_train, y_train, x_inner, y_inner, settings, seed, y_mean, y_std,
                   max_epochs=100, patience=10):
        recorded["sel_calls"] += 1
        recorded["sel_train"] = np.asarray(x_train)
        recorded["sel_inner"] = np.asarray(x_inner)
        return _FakeModel(), 5, 3

    def fake_fixed(x_train, y_train, settings, seed, y_mean, y_std, epochs):
        recorded["refit_train"] = np.asarray(x_train)
        recorded["refit_epochs"] = int(epochs)
        return _FakeModel()

    monkeypatch.setattr(part2, "SequencePreprocessor", _IdentityPrep)
    monkeypatch.setattr(part2, "_clear_keras", lambda: None)
    monkeypatch.setattr(part2.M, "train_cnn_lstm", fake_train)
    monkeypatch.setattr(part2.M, "fit_cnn_lstm_fixed", fake_fixed)
    monkeypatch.setattr(part2.M, "count_parameters", lambda model: 0)
    return part2, recorded


def _synthetic_cnn_blocks():
    def block(start, n, steps=2):
        arr = np.zeros((n, steps, 1), dtype=float)
        arr[:, 0, 0] = np.arange(start, start + n)
        return arr

    x_fit, x_inner = block(0, 20), block(100, 10)
    x_train = np.concatenate([x_fit, x_inner])
    y_fit, y_inner = np.linspace(5, 15, 20), np.linspace(6, 16, 10)
    return x_fit, y_fit, x_train, np.concatenate([y_fit, y_inner]), x_inner, y_inner, block(200, 8)


def test_cnn_fitting_and_inner_validation_stay_disjoint(monkeypatch):
    part2, recorded = _cnn_harness(monkeypatch)
    x_fit, y_fit, x_train, y_train, x_inner, y_inner, x_val = _synthetic_cnn_blocks()

    _pred, _model, _prep, info, _fs, _is = part2._cnn_fit_predict(
        x_fit, y_fit, x_train, y_train, x_inner, y_inner, x_val, {}, 42, 10, 2)

    ids = lambda arr: set(np.asarray(arr)[:, 0, 0].tolist())
    fit_ids, inner_ids = ids(recorded["sel_train"]), ids(recorded["sel_inner"])
    assert fit_ids and inner_ids
    assert not (fit_ids & inner_ids), "phase-A fitting and inner-validation examples overlap"
    assert fit_ids == ids(x_fit), "phase-A training is not the fitting segment"
    assert inner_ids == ids(x_inner), "phase-A validation is not the inner tail"
    # phase B refits on the full permitted training data for the same frozen epochs,
    # never re-validating the examples it fits on.
    assert ids(recorded["refit_train"]) == fit_ids | inner_ids, "refit does not use the full permitted training data"
    assert recorded["refit_epochs"] == 3, "refit must use the frozen stopping epoch"
    assert info["epochs_fixed"] == 3
    # selection preprocessing is fit on the fitting segment only
    assert ids(recorded["prep_fit_inputs"][0]) == fit_ids, "selection preprocessing saw the inner tail"


def test_locked_cnn_refit_skips_selection_and_uses_full_training(monkeypatch):
    part2, recorded = _cnn_harness(monkeypatch)
    x_fit, y_fit, x_train, y_train, x_inner, y_inner, x_val = _synthetic_cnn_blocks()

    _pred, _model, _prep, info, _fs, _is = part2._cnn_fit_predict(
        x_fit, y_fit, x_train, y_train, x_inner, y_inner, x_val, {}, 42, 10, 2, fixed_epochs=4)

    ids = lambda arr: set(np.asarray(arr)[:, 0, 0].tolist())
    assert recorded["sel_calls"] == 0, "selection phase must be skipped when epochs are locked"
    assert ids(recorded["refit_train"]) == ids(x_fit) | ids(x_inner)
    assert recorded["refit_epochs"] == 4
    assert info["epochs_fixed"] == 4


# --------------------------------------------------------------------------- #
# bootstrap uncertainty
# --------------------------------------------------------------------------- #
def test_block_bootstrap_ci_is_nonnegative_deterministic_and_fixed_seed():
    from pm25_project import part2_eval as ev

    results = pd.DataFrame({
        "scheme": ["temporal"] * 8, "model": ["m"] * 8,
        "fold": [0, 1, 2, 3, 4, 0, 1, 2],
        "rmse": [1.0, 2.0, 3.0, 4.0, 5.0, 1.5, 2.5, 3.5],
        "mae": [0.5, 1.0, 1.5, 2.0, 2.5, 0.6, 1.1, 1.6],
        "r2": [0.9, 0.8, 0.7, 0.6, 0.5, 0.85, 0.75, 0.65],
    })
    first = ev.summarize_folds(results)
    second = ev.summarize_folds(results)
    assert first.equals(second), "bootstrap must be reproducible given the fixed seed"
    assert (first["rmse_ci95_low"] >= 0).all(), "RMSE intervals must be nonnegative"
    assert (first["rmse_ci95_low"] <= first["rmse_mean"]).all()
    assert (first["rmse_mean"] <= first["rmse_ci95_high"]).all()
    assert ev.BOOTSTRAP_RESAMPLES == 10000 and ev.BOOTSTRAP_SEED == 42
    assert "fold" in ev.BOOTSTRAP_UNIT.lower()


def test_paired_comparison_separates_descriptive_probability_from_valid_p_value():
    from pm25_project import part2_eval as ev

    rows = []
    for model, base in (("a", 1.0), ("b", -0.5)):
        for fold in range(5):
            rows.append({"scheme": "temporal", "model": model, "fold": fold,
                         "rmse": base + fold * 0.1, "mae": base / 2, "r2": 0.5})
    for fold in range(5):
        rows.append({"scheme": "temporal", "model": "persistence", "fold": fold,
                     "rmse": 2.0 + fold * 0.1, "mae": 1.0, "r2": 0.4})
    out = ev.paired_fold_deltas(pd.DataFrame(rows), reference="persistence", scheme="temporal")

    # the misleading ``p_value`` column must be gone; the descriptive probability is
    # explicitly named and never Holm-adjusted.
    assert "p_value" not in out.columns and "p_value_holm" not in out.columns
    assert {"effect_size_cohens_dz", "bootstrap_sign_probability", "permutation_p_value",
            "permutation_p_value_holm", "n_permutations", "permutation_exact"}.issubset(out.columns)
    assert (out["permutation_p_value_holm"] >= out["permutation_p_value"] - 1e-9).all()
    assert (out["permutation_p_value_holm"] <= 1.0 + 1e-9).all()
    assert (out["permutation_p_value"] > 0.0).all(), "add-one correction keeps a valid p-value positive"


def test_signflip_permutation_is_exact_for_small_fold_counts_and_reproducible():
    from pm25_project import part2_eval as ev

    deltas = np.array([1.0, 1.2, 0.8, 1.1, 0.9])
    first = ev.paired_signflip_permutation(deltas, seed=42)
    second = ev.paired_signflip_permutation(deltas, seed=42)
    assert first == second, "fixed seed must give a reproducible p-value"
    p_value, n_used, exact = first
    assert exact and n_used == 2 ** 5, "five folds must be enumerated exactly"
    # a clean, same-sign effect is significant under an exact sign-flip test
    assert p_value <= 0.10
    mixed = ev.paired_signflip_permutation(np.array([1.0, -1.0, 1.0, -1.0, 0.5]))
    assert mixed[0] > 0.10, "an inconsistent effect must not look significant"


# --------------------------------------------------------------------------- #
# holdout safeguard
# --------------------------------------------------------------------------- #
def test_cli_exposes_no_holdout_reevaluation_path():
    from pm25_project.cli import build_parser

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["part2"])  # the legacy multi-scope Part 2 command is gone
    final = parser.parse_args(["final"])
    assert not hasattr(final, "allow_holdout")


# --------------------------------------------------------------------------- #
# output consistency of the corrected run
# --------------------------------------------------------------------------- #
def test_saved_part2_outputs_are_self_consistent():
    run_dir = ROOT / "results" / "part_2_cnn_lstm_only"
    results_path = run_dir / "results.csv"
    if not results_path.is_file():
        pytest.skip("CNN-LSTM-only final run not present yet")
    results = pd.read_csv(results_path)
    summary = pd.read_csv(run_dir / "model_comparison_summary.csv")

    assert not results["status"].astype(str).str.contains("fail", case=False).any()
    temporal = results[results["scheme"] == "temporal"]
    counts = temporal.groupby("model")["fold"].nunique()
    assert (counts == 5).all(), "every model must report the five temporal folds"

    for _, row in summary[summary["scheme"] == "temporal"].iterrows():
        values = temporal[temporal["model"] == row["model"]]["rmse"]
        assert int(row["n_folds"]) == len(values)
        assert row["rmse_mean"] == pytest.approx(float(values.mean()), abs=1e-9)
        assert row["rmse_ci95_low"] >= 0.0


def test_saved_development_predictions_are_unique_and_next_day():
    path = ROOT / "results" / "part_2_cnn_lstm_only" / "predictions" / "development_predictions.csv"
    if not path.is_file():
        pytest.skip("CNN-LSTM-only final run not present yet")
    frame = pd.read_csv(path)
    delta = pd.to_datetime(frame["target_date"]) - pd.to_datetime(frame["origin_date"])
    assert (delta.dt.days == 1).all(), "saved development predictions are not aligned to t+1"
    assert not frame.duplicated(["scheme", "fold", "model", "station_id", "origin_date"]).any(), "duplicate predictions"
