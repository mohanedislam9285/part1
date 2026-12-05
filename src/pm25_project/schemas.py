EXPLORATORY_DATA = [
    "variable", "family", "type", "unit", "n_total", "n_missing", "pct_missing",
    "n_unique", "modalities", "min", "q1", "median", "q3", "max", "mean", "std",
    "skewness", "kurtosis", "iqr", "n_out_iqr", "pct_out_iqr", "n_out_z",
    "pct_out_z", "n_sentinel_low", "n_sentinel_high", "n_removed_total",
    "target_assoc", "notes",
]

EXPLORATORY_TEMPORAL = [
    "variable", "node_id", "n_records", "t_min", "t_max",
    "sampling_interval_median_sec", "sampling_interval_std_sec",
    "pct_missing_intervals", "acf_lag1", "acf_lag7", "pacf_lag1", "ljung_box_p",
    "adf_p", "kpss_p", "trend_slope_per_day", "trend_pval", "target_drift_stat",
    "target_drift_pval", "n_days_above_25", "n_days_above_50",
    "pct_days_above_25", "pct_days_above_50", "n_cycles_observed",
    "no2_pct_missing_by_month", "co_pct_missing_by_month",
    "o3_pct_missing_by_month", "notes",
]

# --- Part 2 model-training / evaluation contracts ---------------------------
# One row per model x scheme x fold x repetition, on the original ug/m3 scale.
RESULTS = [
    "run_id", "scheme", "scheme_role", "fold", "model", "rmse", "mae", "r2",
    "n_predictions", "train_seconds", "inference_seconds", "inference_per_1k_ms",
    "config_id", "seed", "status",
]

# Predeclared search space, per-trial records and the locked final settings.
HYPERPARAMETERS = [
    "run_id", "model", "scheme", "fold", "trial_id", "param_set", "n_trials_in_search",
    "selection_metric", "selection_value", "selected", "n_train", "n_inner_val",
    "train_seconds", "seed", "status",
]

# One row per executed run (date, versions, hardware, hashes, folds, runtime).
EXPERIMENTS = [
    "run_id", "run_date_utc", "python", "platform", "hardware", "numpy", "pandas",
    "scikit_learn", "tensorflow", "model", "scheme", "seeds", "data_sha256",
    "config_sha256", "folds", "runtime_seconds", "status", "notes",
]

# Per-prediction records used to rebuild every metric table.
PREDICTIONS = [
    "run_id", "scheme", "fold", "model", "station_id", "origin_date", "target_date",
    "observed", "predicted", "split",
]

# --- Final-submission analytical contracts ----------------------------------
# Corrected paired comparisons (descriptive bootstrap probability kept separate
# from a valid paired sign-flip permutation p-value).
COMPARISONS = [
    "scheme", "model", "reference", "metric", "n_folds", "mean_delta", "sd_delta",
    "ci95_low", "ci95_high", "effect_size_cohens_dz", "practical_difference",
    "bootstrap_sign_probability", "permutation_p_value", "permutation_p_value_holm",
    "n_permutations", "permutation_exact",
]

# Permutation feature importance computed on validation folds (never the holdout).
FEATURE_IMPORTANCE = [
    "run_id", "scheme", "fold", "model", "feature", "importance_mean", "importance_sd",
    "n_repeats", "n_samples", "seed",
]

# Rank stability of feature importance across folds / schemes / models.
RANKING_STABILITY = [
    "feature", "comparison", "scope_a", "scope_b", "n_common", "spearman_rho",
    "jaccard_top3", "jaccard_top5", "notes",
]

# Ablation outcomes with fold-level delta RMSE (ablated minus full).
ABLATION = [
    "run_id", "ablation", "kind", "model", "scheme", "fold", "removed", "rmse",
    "delta_rmse", "status", "notes",
]

# Training-size sensitivity (fraction of the permitted training data used).
SENSITIVITY = [
    "run_id", "model", "scheme", "fold", "train_fraction", "n_train", "rmse", "mae",
    "r2", "n_predictions", "train_seconds", "seed", "status",
]

# Validation-scheme optimism gap: temporal (unbiased) vs random (diagnostic) folds.
OPTIMISM = [
    "model", "metric", "temporal_mean", "standard_mean", "optimism_gap",
    "temporal_n_folds", "standard_n_folds", "notes",
]

# Which brief-required model families ran, and why any could not.
MODEL_CAPABILITIES = [
    "family", "models", "status", "evidence",
]

# Largest-error local cases (low/medium/high/extreme + worst day).
LOCAL_ERROR_CASES = [
    "run_id", "model", "case", "n_cases", "rmse", "mae", "mean_residual",
    "min_observed", "max_observed", "example_station", "example_target_date",
]
