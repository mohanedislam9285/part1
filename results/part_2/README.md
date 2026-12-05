# Final submission — PM2.5 one-day-ahead forecasting

Run `final-20261204213447-seed42` · seed `42` · assigned primary model `cnn_lstm` · development-selected model `cnn_lstm`.

## Reproduce

```powershell
$env:PYTHONPATH="src"
python -m pm25_project.cli final --config src/configs/project.yaml
python -m pytest src/tests -q
```

The `final` command writes every artefact into this directory. It trains and evaluates only the assigned CNN–LSTM on saved folds and **never** evaluates the reserved holdout (it was accessed earlier in the project; no flag re-enables it here).

## Environment

- python: `3.12.10`
- platform: `Windows-11-10.0.26300-SP0`
- numpy: `2.1.2`
- pandas: `3.0.3`
- scikit_learn: `1.8.0`
- tensorflow: `2.19.1`
- hardware: `AMD64 / Intel64 Family 6 Model 186 Stepping 2, GenuineIntel / Windows 11`

## Artefact map

| File | Contents |
| --- | --- |
| `Exploratory_Data.csv`, `Exploratory_temporal.csv` (in `results/`) | Part 1 exploratory tables |
| `results.csv` | one row per scheme × fold × model (RMSE, MAE, R², timings) |
| `model_comparison_summary.csv` | fold mean/SD + 95% block-bootstrap CI per model |
| `comparisons.csv` | empty by design: no between-model comparisons in CNN–LSTM-only scope |
| `hyperparameters.csv` | every tuning trial, its inner RMSE and whether it was selected |
| `experiments.csv` | run date, versions, hardware, data/config hashes, runtime |
| `feature_importance.csv`, `standardized_coefficients.csv`, `ranking_stability.csv` | explainability |
| `ablation.csv` | fold-level ΔRMSE for feature-group / preprocessing ablations |
| `sensitivity.csv` | training-size sensitivity at 10/25/50/75/100% |
| `optimism_gaps.csv` | random (diagnostic) minus temporal (primary) metric means |
| `local_error_cases.csv` | low/medium/high/extreme + largest-error day |
| `model_capabilities.csv` | confirms CNN–LSTM is the sole learned model in scope |
| `search_space.csv` | predeclared bounded search space |
| `predictions/development_predictions.csv` | per-prediction records (development only) |
| `models/selected_model_config.json` (+ fitted members) | saved development-selected model |
| `figures/*.png` | model comparison, sensitivity, importance, ablation, error analysis |
| `tables/*.csv` | error breakdowns by season / station / PM2.5 level / month |
| `TECHNICAL_REPORT.md`, `PM2.5_Part2_Technical_Report.pdf` | technical report (10–15 pages) |
| `PM2.5_Part2_Presentation.pptx` | ~15-minute oral presentation |

## Holdout

The reserved holdout was accessed earlier in the project, so it is not a pristine test. This CNN-LSTM-only run neither evaluates nor reports it; no model, feature, threshold or epoch was chosen from it, and no untouched final test remains available.

## Selected model (temporal fold-mean RMSE)

| model | n_folds | rmse_mean | rmse_ci95_low | rmse_ci95_high | mae_mean | r2_mean |
| --- | --- | --- | --- | --- | --- | --- |
| cnn_lstm | 5 | 8.7505 | 5.1399 | 15.1085 | 4.0904 | 0.1701 |
