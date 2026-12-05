"""CNN-LSTM-only final-submission scope and artefact checks."""
from __future__ import annotations
import inspect
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from pm25_project import final_analysis as FA
from pm25_project import final_models as FM
from pm25_project import final_pipeline as FP
from pm25_project.schemas import COMPARISONS, MODEL_CAPABILITIES

ROOT = Path(__file__).resolve().parents[2]
FINAL_DIR = ROOT / "results" / "part_2_cnn_lstm_only"

def test_only_assigned_cnn_lstm_is_in_scope():
    assert FM.MODEL_ROSTER == ["cnn_lstm"]
    assert FM.FAMILY_COVERAGE == {"assigned_model": ["cnn_lstm"]}
    assert FM.TABULAR_SEARCH_SPACE == {}
    assert FM.ENSEMBLE_MEMBERS == []
    assert FA.IMPORTANCE_MODELS == ["cnn_lstm"]
    assert FA.SENSITIVITY_MODELS == []

def test_final_pipeline_rejects_other_models_and_has_no_holdout_path():
    for func in (FP.run_final, FP.run_submission):
        assert "allow_holdout" not in inspect.signature(func).parameters
    with pytest.raises(ValueError, match="only the assigned CNN-LSTM"):
        FP.run_final({}, ROOT, models=["ridge"])
    with pytest.raises(ValueError, match="Only cnn_lstm"):
        FP.run_submission({}, ROOT, models=["cnn_lstm", "ridge"], make_report=False)

def test_non_cnn_ablation_is_rejected():
    with pytest.raises(ValueError, match="only cnn_lstm"):
        FA._score_fixed({}, "ridge", np.zeros((4, 2, 1)), np.zeros(4),
                        np.zeros((2, 2, 1)), np.zeros(2), seed=42)

def test_model_capability_schema_records_only_cnn_lstm():
    caps = FP._capabilities()
    assert list(caps.columns) == MODEL_CAPABILITIES
    assert caps["models"].tolist() == ["cnn_lstm"]
    assert len(caps) == 1

@pytest.mark.skipif(not (FINAL_DIR / "run_manifest.json").is_file(), reason="CNN-LSTM-only run artefacts absent")
def test_final_manifest_is_cnn_only_and_does_not_evaluate_holdout():
    manifest = json.loads((FINAL_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["models"] == ["cnn_lstm"]
    assert manifest["holdout_evaluated"] is False
    assert manifest["holdout_previous_access"] is True
    assert manifest["assigned_primary_model"] == "cnn_lstm"

@pytest.mark.skipif(not (FINAL_DIR / "predictions" / "development_predictions.csv").is_file(), reason="CNN-LSTM-only predictions absent")
def test_saved_predictions_are_cnn_only_finite_and_one_day_ahead():
    preds = pd.read_csv(FINAL_DIR / "predictions" / "development_predictions.csv")
    assert preds["model"].unique().tolist() == ["cnn_lstm"]
    assert np.isfinite(preds["predicted"]).all()
    origin, target = pd.to_datetime(preds["origin_date"]), pd.to_datetime(preds["target_date"])
    assert ((target - origin).dt.days == 1).all()

@pytest.mark.skipif(not (FINAL_DIR / "comparisons.csv").is_file(), reason="CNN-LSTM-only comparison file absent")
def test_between_model_comparisons_are_empty_in_single_model_scope():
    comp = pd.read_csv(FINAL_DIR / "comparisons.csv")
    assert list(comp.columns) == COMPARISONS
    assert comp.empty
