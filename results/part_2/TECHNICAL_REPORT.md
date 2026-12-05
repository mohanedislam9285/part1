# One-day-ahead PM2.5 forecasting — final technical report

Run `final-20261204213447-seed42` · seed `42` · target unit `ug/m3` · assigned primary model `cnn_lstm` · development-selected model `cnn_lstm`.

## 1. Introduction
Daily station-level one-day-ahead PM2.5 forecasting: the forecast is issued at the end of day *t* for day *t+1*, in µg/m³. This report is generated from the saved CSV artefacts of the final run and reports only what those files contain.

## 2. Problem statement and research questions
- RQ1: How accurately does the assigned CNN–LSTM forecast next-day PM2.5 under leakage-safe validation?
- RQ2: How stable are CNN–LSTM feature-importance rankings across validation folds?
- RQ3: Which features carry the most predictive signal, and how stable is that ranking?
- RQ4: How sensitive are the results to validation scheme, training size and preprocessing?

## 3. Related work
CNN–LSTM combines convolutional feature extraction with recurrent sequence modelling. LSTM was introduced to address long-range dependency learning (Hochreiter and Schmidhuber, 1997); this project evaluates the assigned hybrid using temporal validation and origin-safe predictors.

## 4. Assigned technique and scope
The group-scoped Part 2 implementation contains one learned model: the assigned CNN–LSTM (causal Conv1D feature extractor followed by an LSTM). No other estimator, ensemble, or learned baseline is trained or scored in this Part 2 run.

| family | models | status |
| --- | --- | --- |
| assigned_model | cnn_lstm | ran |

## 5. Architecture and pipeline
Phase A tunes the CNN–LSTM on a chronological *fitting* segment and picks a stopping epoch on a later inner tail; all preprocessing for this phase is fit on the fitting segment only. Phase B refits on the full permitted training data for that frozen epoch count with no validation set, so no example is ever used both to stop training and to report.

## 6. Dataset and features
Predictors come from the Part 1 contract only: cyclic calendar terms known in advance, the origin-day PM2.5 lag, and gap-safe trailing rolling means. No AOD, meteorology, NO2, CO or O3 value is used, because forecast-origin availability is undocumented. Sequences never bridge a station boundary or a missing day.

Feature columns: `['day_of_week_sin', 'day_of_week_cos', 'day_of_year_sin', 'day_of_year_cos', 'pm25_lag1', 'pm25_roll3_mean', 'pm25_roll7_mean']`.

| scheme | n_predictions | n_stations | first_target | last_target |
| --- | --- | --- | --- | --- |
| spatial | 6740 | 85 | 2017-04-10 | 2024-12-05 |
| standard | 6740 | 85 | 2017-04-10 | 2024-12-05 |
| temporal | 6110 | 85 | 2019-04-30 | 2024-12-05 |

## 7. Experimental protocol
The CNN–LSTM is evaluated on five expanding temporal folds with a one-day embargo; station-grouped and random folds are secondary diagnostics. Hyperparameter and stopping-epoch selection uses development data only. There is no cross-model selection because only CNN–LSTM is in scope.

| model | n_folds | rmse_mean | rmse_sd | rmse_ci95_low | rmse_ci95_high | mae_mean | r2_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_lstm | 5 | 8.7505 | 7.0144 | 5.1399 | 15.1085 | 4.0904 | 0.1701 |

## 8. Quantitative results
Temporal predictions evaluated: 6110. RMSE is primary; MAE and R² are supporting; all on µg/m³.

| scheme | model | n_folds | rmse_mean | mae_mean | r2_mean |
| --- | --- | --- | --- | --- | --- |
| spatial | cnn_lstm | 5 | 8.2251 | 3.4900 | 0.2048 |
| standard | cnn_lstm | 5 | 8.4281 | 3.4430 | 0.1512 |
| temporal | cnn_lstm | 5 | 8.7505 | 4.0904 | 0.1701 |

### 8.1 Primary temporal fold detail
| fold | model | rmse | mae | r2 | n_predictions |
| --- | --- | --- | --- | --- | --- |
| 1 | cnn_lstm | 5.4471 | 3.6940 | 0.0583 | 622 |
| 2 | cnn_lstm | 5.2005 | 3.5545 | 0.2675 | 356 |
| 3 | cnn_lstm | 21.2188 | 5.9127 | -0.0064 | 733 |
| 4 | cnn_lstm | 4.9257 | 3.5314 | 0.3713 | 1450 |
| 5 | cnn_lstm | 6.9606 | 3.7592 | 0.1599 | 2949 |

### 8.2 Optimism gap (random minus temporal)
| model | metric | temporal_mean | standard_mean | optimism_gap |
| --- | --- | --- | --- | --- |
| cnn_lstm | rmse | 8.7505 | 8.4281 | -0.3224 |
| cnn_lstm | mae | 4.0904 | 3.4430 | -0.6474 |
| cnn_lstm | r2 | 0.1701 | 0.1512 | -0.0189 |

## 9. Statistical analysis
Between-model significance tests are not applicable because the assigned scope contains one learned model. Fold-level uncertainty intervals describe variation across the available validation folds and should be interpreted cautiously because only five primary folds are available.

_(no comparisons)_

## 10. Ablation study
ΔRMSE = RMSE(ablated) − RMSE(full); positive means the component helped. Environmental families are recorded as not applicable because they were never part of the contract.

| model | ablation | kind | status | delta_rmse |
| --- | --- | --- | --- | --- |
| cnn_lstm | drop_aod | environmental | not_applicable | nan |
| cnn_lstm | drop_calendar | feature_group | ok | -0.1692 |
| cnn_lstm | drop_co | environmental | not_applicable | nan |
| cnn_lstm | drop_meteorology | environmental | not_applicable | nan |
| cnn_lstm | drop_no2 | environmental | not_applicable | nan |
| cnn_lstm | drop_o3 | environmental | not_applicable | nan |
| cnn_lstm | drop_origin_lag | feature_group | ok | 0.2319 |
| cnn_lstm | drop_rolling | feature_group | ok | -0.0296 |
| cnn_lstm | full | reference | ok | 0.0000 |
| cnn_lstm | no_missingness_indicators | preprocessing | ok | 0.1410 |
| cnn_lstm | target_log1p | preprocessing | ok | -0.0075 |

## 11. Error analysis
| model | case | n_cases | rmse | mae | mean_residual |
| --- | --- | --- | --- | --- | --- |
| cnn_lstm | pm25_low | 3615 | 3.9473 | 3.0854 | 2.4480 |
| cnn_lstm | pm25_medium | 2334 | 4.7876 | 3.7363 | -2.7091 |
| cnn_lstm | pm25_high | 148 | 18.1482 | 16.7987 | -16.7421 |
| cnn_lstm | pm25_extreme | 13 | 170.4290 | 134.0694 | -134.0694 |
| cnn_lstm | largest_error_day | 3 | 32.3930 | 32.3759 | -32.3759 |

### 11.1 Error by season
| season | model | rmse | mae | r2 | n_samples | mean_residual |
| --- | --- | --- | --- | --- | --- | --- |
| autumn | cnn_lstm | 5.7191 | 3.7729 | 0.2976 | 1485 | -0.3779 |
| spring | cnn_lstm | 5.1309 | 3.4313 | 0.0859 | 816 | 0.6331 |
| summer | cnn_lstm | 6.4663 | 3.5303 | 0.1388 | 3189 | 0.2401 |
| winter | cnn_lstm | 23.1673 | 7.1653 | -0.0048 | 620 | -3.8953 |

### 11.2 Error by observed PM2.5 level
| pm25_level | model | rmse | mae | r2 | n_samples | mean_residual |
| --- | --- | --- | --- | --- | --- | --- |
| 0-10 | cnn_lstm | 3.9473 | 3.0854 | -1.7751 | 3615 | 2.4480 |
| 10-25 | cnn_lstm | 4.7876 | 3.7363 | -0.8648 | 2334 | -2.7091 |
| 25-50 | cnn_lstm | 18.1482 | 16.7987 | -8.0135 | 148 | -16.7421 |
| 50-100 | cnn_lstm | 61.1686 | 59.7482 | -25.8883 | 6 | -59.7482 |
| 100+ | cnn_lstm | 225.2456 | 197.7733 | -3.4795 | 7 | -197.7733 |

### 11.3 Error by station (most-observed 15)
| station_id | model | rmse | mae | r2 | n_samples |
| --- | --- | --- | --- | --- | --- |
| PUENTE MAYORGA::36.180100::-5.382500 | cnn_lstm | 5.4032 | 4.4359 | 0.1131 | 161 |
| MADREVIEJA::36.204420::-5.404710 | cnn_lstm | 4.3757 | 3.3173 | 0.3332 | 159 |
| FR02020::43.510560::5.219724 | cnn_lstm | 8.1403 | 5.6636 | -0.2303 | 157 |
| CORTIJILLOS::36.190480::-5.435760 | cnn_lstm | 5.4909 | 4.3277 | -0.0308 | 157 |
| SAGUNT PORT::39.667222::-0.234722 | cnn_lstm | 3.5443 | 2.8603 | -0.4486 | 152 |
| HOSTELERÍA::36.203880::-5.383710 | cnn_lstm | 6.6352 | 4.1384 | 0.1546 | 150 |
| ECONOMATO::36.186200::-5.380800 | cnn_lstm | 6.4610 | 4.3033 | -0.0159 | 148 |
| GUADARRANQUE::36.182100::-5.411410 | cnn_lstm | 28.5465 | 6.8757 | 0.0036 | 148 |
| CASTELLÓ-GRAU::39.981944::0.010556 | cnn_lstm | 3.7979 | 2.9538 | 0.5627 | 146 |
| CAMPAMENTO::36.179430::-5.376970 | cnn_lstm | 6.0752 | 4.6368 | -0.3068 | 145 |
| SAN ROQUE (S6)::36.212040::-5.430270 | cnn_lstm | 21.2119 | 5.4417 | -0.0076 | 122 |
| E4:RINCONCILLO::36.161700::-5.442600 | cnn_lstm | 9.1968 | 4.8011 | -0.2809 | 121 |
| VALÈNCIA - AVD. FRANCIA::39.457500::-0.342778 | cnn_lstm | 5.7185 | 4.2249 | -0.1430 | 120 |
| LOS BARRIOS::36.175380::-5.480830 | cnn_lstm | 39.2316 | 8.7461 | -0.0238 | 119 |
| CASTELLÓ-PENYETA::40.012778::-0.057222 | cnn_lstm | 3.2980 | 2.9038 | -3.6961 | 117 |

### 11.4 Monthly error (primary temporal folds)
| model | month | rmse | mae | r2 | n_samples |
| --- | --- | --- | --- | --- | --- |
| cnn_lstm | 2019-04 | 29.4012 | 18.2209 | -0.5888 | 3 |
| cnn_lstm | 2019-05 | 7.0766 | 4.3273 | -0.2201 | 33 |
| cnn_lstm | 2019-07 | 3.6871 | 2.8349 | 0.2195 | 14 |
| cnn_lstm | 2019-08 | 3.0087 | 2.6018 | -0.2793 | 33 |
| cnn_lstm | 2020-01 | 10.5635 | 9.5230 | -0.7897 | 15 |
| cnn_lstm | 2020-02 | 6.7643 | 3.3384 | 0.1475 | 35 |
| cnn_lstm | 2020-03 | 10.5424 | 9.8812 | -101.6114 | 6 |
| cnn_lstm | 2020-05 | 1.5505 | 1.3142 | -0.0040 | 9 |
| cnn_lstm | 2020-06 | 4.4218 | 3.2860 | 0.0426 | 142 |
| cnn_lstm | 2020-07 | 4.4948 | 3.1984 | 0.3188 | 176 |
| cnn_lstm | 2020-08 | 4.8708 | 4.1236 | -0.2008 | 137 |
| cnn_lstm | 2020-09 | 2.7378 | 2.3598 | 0.3869 | 16 |
| cnn_lstm | 2020-10 | 4.2011 | 3.4528 | -0.7638 | 66 |
| cnn_lstm | 2020-11 | 13.1631 | 6.4882 | 0.0548 | 18 |
| cnn_lstm | 2021-01 | 9.2630 | 7.8290 | -0.8497 | 6 |
| cnn_lstm | 2021-03 | 5.7458 | 4.6880 | -0.1348 | 47 |
| cnn_lstm | 2021-06 | 3.2433 | 2.5868 | 0.4892 | 8 |
| cnn_lstm | 2021-07 | 4.1804 | 2.9966 | 0.3890 | 82 |
| cnn_lstm | 2021-08 | 3.5592 | 2.8092 | 0.3802 | 91 |
| cnn_lstm | 2021-09 | 4.1447 | 3.8398 | 0.2649 | 14 |
| cnn_lstm | 2021-10 | 3.9507 | 3.3054 | 0.4785 | 27 |
| cnn_lstm | 2021-11 | 7.2192 | 3.5922 | 0.1091 | 191 |
| cnn_lstm | 2021-12 | 7.3934 | 4.4096 | 0.1355 | 58 |
| cnn_lstm | 2022-01 | 28.6742 | 8.1984 | -0.0485 | 234 |
| cnn_lstm | 2022-02 | 26.2512 | 6.7106 | 0.0195 | 178 |
| cnn_lstm | 2022-03 | 9.9245 | 9.2475 | -8.8293 | 4 |
| cnn_lstm | 2022-06 | 4.1929 | 3.1776 | -0.4606 | 18 |
| cnn_lstm | 2022-07 | 5.3277 | 4.1438 | -0.2764 | 21 |
| cnn_lstm | 2022-08 | 4.2599 | 3.2546 | 0.3850 | 24 |
| cnn_lstm | 2022-11 | 4.3751 | 3.9763 | -12.8609 | 5 |
| cnn_lstm | 2023-04 | 4.0916 | 3.2893 | -0.5722 | 43 |
| cnn_lstm | 2023-05 | 5.4670 | 4.0351 | -0.8225 | 105 |
| cnn_lstm | 2023-06 | 3.3204 | 2.5460 | 0.5887 | 122 |
| cnn_lstm | 2023-07 | 4.1148 | 3.5305 | 0.1384 | 83 |
| cnn_lstm | 2023-08 | 4.3383 | 3.2241 | 0.3160 | 326 |
| cnn_lstm | 2023-09 | 5.3273 | 3.8768 | 0.1525 | 177 |
| cnn_lstm | 2023-10 | 4.5174 | 3.2394 | 0.4505 | 415 |
| cnn_lstm | 2023-11 | 3.7924 | 3.0643 | 0.4341 | 117 |
| cnn_lstm | 2023-12 | 10.8223 | 8.2521 | 0.1690 | 62 |
| cnn_lstm | 2024-02 | 12.4706 | 12.4643 | -636.4536 | 3 |
| cnn_lstm | 2024-03 | 4.1819 | 3.0837 | -0.0206 | 37 |
| cnn_lstm | 2024-04 | 3.9718 | 3.1534 | 0.3231 | 263 |
| cnn_lstm | 2024-05 | 4.7290 | 2.8778 | 0.2826 | 266 |
| cnn_lstm | 2024-06 | 4.3545 | 3.1837 | -0.1317 | 484 |
| cnn_lstm | 2024-07 | 7.6471 | 3.7439 | 0.0387 | 806 |
| cnn_lstm | 2024-08 | 9.3225 | 4.1487 | 0.0444 | 622 |
| cnn_lstm | 2024-09 | 4.2115 | 3.2129 | 0.3053 | 196 |
| cnn_lstm | 2024-10 | 5.7020 | 4.5271 | -0.3181 | 165 |
| cnn_lstm | 2024-11 | 11.0010 | 7.7643 | -0.5280 | 78 |
| cnn_lstm | 2024-12 | 10.2021 | 7.5225 | -0.1059 | 29 |

## 12. Explainability
### 12.1 Full permutation importance
| model | feature | importance_mean | importance_sd |
| --- | --- | --- | --- |
| cnn_lstm | pm25_lag1 | 0.6421 | 0.0659 |
| cnn_lstm | pm25_roll3_mean | 0.2088 | 0.0365 |
| cnn_lstm | pm25_roll7_mean | 0.1760 | 0.0490 |
| cnn_lstm | day_of_year_cos | 0.1137 | 0.0392 |
| cnn_lstm | day_of_year_sin | 0.0446 | 0.0307 |
| cnn_lstm | day_of_week_cos | 0.0187 | 0.0228 |
| cnn_lstm | day_of_week_sin | -0.0037 | 0.0397 |
Importance is a permutation diagnostic on validation folds; it is not causal.

## 13. Training-size sensitivity
| model | train_fraction | rmse |
| --- | --- | --- |
| cnn_lstm | 0.1000 | 9.5011 |
| cnn_lstm | 0.2500 | 8.8987 |
| cnn_lstm | 0.5000 | 8.8028 |
| cnn_lstm | 0.7500 | 8.7072 |
| cnn_lstm | 1.0000 | 8.6971 |

## 14. Discussion
The sole learned model evaluated is **cnn_lstm**. Its reported performance describes the selected CNN–LSTM configuration on the predefined development folds; it does not establish that CNN–LSTM is superior to unimplemented model families.

## 15. Limitations
Five folds make all intervals coarse and give the paired tests low power. The reserved holdout was accessed earlier in the project; this pipeline never re-evaluates it, and no genuinely untouched future test remains. Environmental predictors are excluded pending availability evidence.

## 16. Conclusion
Part 2 trains and evaluates only the assigned CNN–LSTM, using fold-local preprocessing and development-only tuning. The report makes no perfect-prediction or zero-leakage claim; it documents the validation design, limitations, and previously accessed holdout status.

## Appendix A. Holdout status (previously accessed)
_(no holdout artefact present)_
The reserved holdout was accessed earlier in the project, so it is not a pristine test. This CNN-LSTM-only run neither evaluates nor reports it; no untouched final test remains.

## Appendix B. Reproduction
```
python -m pm25_project.cli final --config src/configs/project.yaml
python -m pytest src/tests -q
```

### Figures
- `model_comparison_temporal.png` — model_comparison
- `error_over_time.png` — error_over_time
- `error_by_season.png` — by_season
- `error_by_pm25_level.png` — by_pm25_level
- `error_by_station.png` — by_station
- `sensitivity_training_size.png` — sensitivity
- `feature_importance.png` — importance
- `ablation_delta_rmse.png` — ablation