"""Part 2 aggregation, uncertainty and error-analysis.

All metrics are computed on the original ug/m3 scale.

Uncertainty uses a **block bootstrap**. The resampling unit is the whole temporal
fold (a contiguous chronological block): each outer fold is drawn with replacement,
which preserves the within-fold day-to-day and station-to-station dependence that a
naive independent-row bootstrap would break. Paired model differences are resampled
with the *same* per-fold draws, so both models always see identical resamples. The
bootstrap seed and the number of resamples are fixed and recorded in every output.

Because there are only five outer folds, the intervals rest on at least five
independent temporal blocks, so they are coarse and must not be read as narrow
evidence or as proof that one model beats another. RMSE fold values are nonnegative,
so their bootstrap intervals are nonnegative by construction. Every figure annotates
its sample size so scales cannot be read as more precise than they are.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import regression_metrics

METRICS = ("rmse", "mae", "r2")

SEASON_OF_MONTH = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn",
}

PM25_BINS = [0, 10, 25, 50, 100, np.inf]
PM25_LABELS = ["0-10", "10-25", "25-50", "50-100", "100+"]

# Block-bootstrap configuration. Recorded in every uncertainty output and echoed
# in the run manifest so the resampling scheme is fully disclosed.
BOOTSTRAP_METHOD = "block bootstrap over temporal folds"
BOOTSTRAP_UNIT = "outer temporal fold (contiguous chronological block)"
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 42
BOOTSTRAP_CONFIDENCE = 0.95


def _bootstrap_index_draws(n_folds: int, resamples: int = BOOTSTRAP_RESAMPLES,
                           seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """Whole-fold resample indices, shape ``(resamples, n_folds)``.

    Each column is a fold drawn with replacement, so every resample keeps whole
    contiguous chronological blocks intact and never reshuffles individual rows.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_folds, size=(resamples, n_folds))


def _bootstrap_ci(values, draws: np.ndarray):
    """Percentile block-bootstrap CI of the mean of ``values``.

    ``draws`` resamples whole folds (columns index into ``values``), so dependence
    inside a fold is preserved. Nonnegative inputs (e.g. RMSE) yield nonnegative
    intervals by construction. Returns ``(low, high, bootstrap_means)``.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), np.array([])
    used = draws[:, : values.size]
    means = values[used].mean(axis=1)
    alpha = (1.0 - BOOTSTRAP_CONFIDENCE) / 2.0
    low, high = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(low), float(high), means


def _holm_adjust(pvalues) -> list[float]:
    """Holm step-down multiple-comparison adjustment over one family of p-values."""
    pvalues = [float(p) for p in pvalues]
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


PERMUTATION_RESAMPLES = 10000
PERMUTATION_SEED = 42


def paired_signflip_permutation(differences, seed: int = PERMUTATION_SEED,
                                n_permutations: int = PERMUTATION_RESAMPLES) -> tuple[float, int, bool]:
    """Valid paired sign-flip permutation test on per-fold paired differences.

    The pairing/blocking unit is the outer fold: each fold contributes one paired
    difference (model minus reference). Under the null of exchangeability the sign
    of each difference is equally likely to be flipped, so the null distribution of
    the mean difference is obtained by enumerating/sampling sign vectors.

    * If ``2 ** n <= n_permutations`` every sign pattern is enumerated exactly and the
      test is exact, so ``exact`` is ``True`` and the number of distinct permutations
      equals ``2 ** n``.
    * Otherwise ``n_permutations`` sign vectors are drawn with a fixed seed.

    Returns ``(p_value, n_permutations_used, exact)``. ``p_value`` is
    ``(1 + #{|permuted mean| >= |observed mean|}) / (1 + n)`` — the standard
    add-one correction so a two-sided p-value is never reported as exactly zero.
    """
    diff = np.asarray(differences, dtype=float)
    diff = diff[np.isfinite(diff)]
    n = diff.size
    if n == 0:
        return float("nan"), 0, False
    observed = abs(float(np.mean(diff)))
    tolerance = 1e-12
    if 2 ** n <= n_permutations:
        signs = np.array([[1.0 if (mask >> i) & 1 else -1.0 for i in range(n)]
                          for mask in range(2 ** n)], dtype=float)
        exact = True
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
        exact = False
    permuted = np.abs((signs * diff).mean(axis=1))
    n_used = int(signs.shape[0])
    p_value = (1.0 + int((permuted >= observed - tolerance).sum())) / (1.0 + n_used)
    return float(p_value), n_used, exact


def summarize_folds(results: pd.DataFrame, group_cols=("scheme", "model")) -> pd.DataFrame:
    """Fold mean/sd plus a 95% block-bootstrap CI for each metric of each model."""
    rows = []
    for keys, chunk in results.groupby(list(group_cols), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = dict(zip(group_cols, keys))
        record["n_folds"] = int(len(chunk))
        for metric in METRICS:
            values = chunk[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            record[f"{metric}_mean"] = float(np.mean(values)) if values.size else float("nan")
            record[f"{metric}_sd"] = float(np.std(values, ddof=1)) if values.size > 1 else float("nan")
            draws = _bootstrap_index_draws(values.size)
            low, high, _ = _bootstrap_ci(values, draws)
            record[f"{metric}_ci95_low"] = low
            record[f"{metric}_ci95_high"] = high
        rows.append(record)
    return pd.DataFrame(rows)


def paired_fold_deltas(results: pd.DataFrame, reference: str = "persistence",
                       scheme: str = "temporal") -> pd.DataFrame:
    """Per-fold metric differences vs a reference with honest uncertainty columns.

    The same whole-fold resamples are reused across every model and metric in the
    family, so paired comparisons see identical draws and are directly comparable.

    Two things are reported *separately* and neither is mislabelled:

    * ``bootstrap_sign_probability`` — a purely *descriptive* share of resampled
      paired means that fall on the opposite side of zero. It is **not** a p-value,
      no Holm correction is applied to it, and it cannot be read as significance.
    * ``permutation_p_value`` — a *valid* paired sign-flip permutation test on the
      per-fold differences (fixed seed, up to 10,000 permutations; exact when
      ``2 ** n_folds`` is small). Holm-adjusted per metric across models in
      ``permutation_p_value_holm``. With only five folds the test has very low
      power, which is stated explicitly wherever the results are reported.

    ``effect_size_cohens_dz`` is the mean paired difference over the SD of the paired
    differences, and ``practical_difference`` repeats the mean difference in the
    metric's own units (µg/m³ for RMSE/MAE).
    """
    subset = results[results["scheme"] == scheme]
    folds = sorted(subset["fold"].unique())
    n_folds = len(folds)
    if n_folds == 0:
        return pd.DataFrame()
    draws = _bootstrap_index_draws(n_folds)
    rows = []
    for model in sorted(subset["model"].unique()):
        if model == reference:
            continue
        pivot = subset[subset["model"].isin([model, reference])].pivot_table(
            index="fold", columns="model", values=list(METRICS), aggfunc="first"
        )
        if model not in pivot.columns.get_level_values(1):
            continue
        for metric in METRICS:
            if (metric, model) not in pivot.columns or (metric, reference) not in pivot.columns:
                continue
            pair = pivot[[(metric, model), (metric, reference)]].dropna()
            delta = (pair[(metric, model)] - pair[(metric, reference)]).to_numpy(dtype=float)
            m = delta.size
            if m == 0:
                continue
            used_draws = draws if m == n_folds else _bootstrap_index_draws(m)
            low, high, means = _bootstrap_ci(delta, used_draws)
            mean = float(np.mean(delta))
            sd = float(np.std(delta, ddof=1)) if m > 1 else float("nan")
            effect = mean / sd if np.isfinite(sd) and sd > 0 else float("nan")
            if means.size:
                # descriptive only: never a p-value, never Holm-adjusted.
                sign_probability = float(min((means <= 0).mean(), (means >= 0).mean()))
            else:
                sign_probability = float("nan")
            p_value, n_perm, exact = paired_signflip_permutation(delta)
            rows.append({
                "scheme": scheme, "model": model, "reference": reference, "metric": metric,
                "n_folds": m, "mean_delta": mean, "sd_delta": sd,
                "ci95_low": low, "ci95_high": high,
                "effect_size_cohens_dz": effect,
                "practical_difference": mean,
                "bootstrap_sign_probability": sign_probability,
                "permutation_p_value": p_value,
                "n_permutations": n_perm,
                "permutation_exact": bool(exact),
            })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["permutation_p_value_holm"] = float("nan")
        for metric in frame["metric"].unique():
            mask = frame["metric"] == metric
            frame.loc[mask, "permutation_p_value_holm"] = _holm_adjust(
                frame.loc[mask, "permutation_p_value"].tolist())
    return frame


COMPARISON_COLUMNS = [
    "scheme", "model", "reference", "metric", "n_folds", "mean_delta", "sd_delta",
    "ci95_low", "ci95_high", "effect_size_cohens_dz", "practical_difference",
    "bootstrap_sign_probability", "permutation_p_value", "permutation_p_value_holm",
    "n_permutations", "permutation_exact",
]


def comparisons_table(results: pd.DataFrame, reference: str = "persistence",
                      schemes=("temporal", "spatial", "standard")) -> pd.DataFrame:
    """Corrected paired comparisons vs ``reference`` for every scheme (-> comparisons.csv)."""
    frames = [paired_fold_deltas(results, reference=reference, scheme=s) for s in schemes]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=COMPARISON_COLUMNS)
    return pd.concat(frames, ignore_index=True)[COMPARISON_COLUMNS]


def monthly_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    frame["target_date"] = pd.to_datetime(frame["target_date"])
    frame["month"] = frame["target_date"].dt.to_period("M").astype(str)
    rows = []
    for (model, month), chunk in frame.groupby(["model", "month"], sort=True):
        record = {"model": model, "month": month}
        record.update(regression_metrics(chunk["observed"], chunk["predicted"]))
        rows.append(record)
    return pd.DataFrame(rows)


def residual_tables(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Error summaries by season, station and observed PM2.5 level."""
    frame = predictions.copy()
    frame["target_date"] = pd.to_datetime(frame["target_date"])
    frame["residual"] = frame["predicted"] - frame["observed"]
    frame["season"] = frame["target_date"].dt.month.map(SEASON_OF_MONTH)
    frame["pm25_level"] = pd.cut(frame["observed"], bins=PM25_BINS, labels=PM25_LABELS, right=False)

    def _agg(group_col, name):
        rows = []
        for (model, key), chunk in frame.groupby(["model", group_col], sort=True, observed=True):
            record = {name: key, "model": model}
            record.update(regression_metrics(chunk["observed"], chunk["predicted"]))
            record["mean_residual"] = float(chunk["residual"].mean())
            rows.append(record)
        return pd.DataFrame(rows)

    return {
        "by_season": _agg("season", "season"),
        "by_station": _agg("station_id", "station_id"),
        "by_pm25_level": _agg("pm25_level", "pm25_level"),
    }


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    fig.clf()
    import matplotlib.pyplot as plt

    plt.close(fig)


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def figure_observed_vs_predicted(predictions: pd.DataFrame, model: str, path: Path) -> None:
    plt = _mpl()
    chunk = predictions[predictions["model"] == model]
    score = regression_metrics(chunk["observed"], chunk["predicted"])
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.scatter(chunk["observed"], chunk["predicted"], s=7, alpha=0.35, edgecolors="none", color="#2b6c8f")
    limit = float(max(chunk["observed"].max(), chunk["predicted"].max())) * 1.05
    ax.plot([0, limit], [0, limit], color="#b23a3a", linewidth=1.0, label="1:1")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Observed PM2.5 (µg/m³)")
    ax.set_ylabel("Predicted PM2.5 (µg/m³)")
    ax.set_title(f"{model}: observed vs predicted\nn={score['n_samples']}  RMSE={score['rmse']:.2f}  R²={score['r2']:.3f}")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, path)


def figure_residual_distribution(predictions: pd.DataFrame, model: str, path: Path) -> None:
    plt = _mpl()
    chunk = predictions[predictions["model"] == model]
    residual = (chunk["predicted"] - chunk["observed"]).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.hist(residual, bins=50, color="#4c72b0", alpha=0.85)
    ax.axvline(0.0, color="#b23a3a", linewidth=1.0)
    ax.axvline(float(np.mean(residual)), color="#dd8452", linewidth=1.0, linestyle="--",
               label=f"mean={np.mean(residual):.2f}")
    ax.set_xlabel("Residual (predicted − observed, µg/m³)")
    ax.set_ylabel("Count")
    ax.set_title(f"{model}: residual distribution (n={len(residual)})")
    ax.legend(fontsize=8)
    _save(fig, path)


def figure_errors_over_time(predictions: pd.DataFrame, models: list[str], path: Path) -> None:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    for model in models:
        monthly = monthly_metrics(predictions[predictions["model"] == model])
        monthly["month_ts"] = pd.to_datetime(monthly["month"] + "-01")
        monthly = monthly.sort_values("month_ts")
        ax.plot(monthly["month_ts"], monthly["rmse"], marker="o", markersize=3, label=model)
    ax.set_ylabel("Monthly RMSE (µg/m³)")
    ax.set_xlabel("Target month")
    ax.set_title("Error over time by model")
    ax.legend(fontsize=8)
    _save(fig, path)


def figure_error_by_group(table: pd.DataFrame, model: str, group_col: str, title: str,
                          path: Path, top_n: int | None = None) -> None:
    plt = _mpl()
    chunk = table[table["model"] == model].copy()
    if top_n is not None:
        chunk = chunk.sort_values("n_samples", ascending=False).head(top_n)
    chunk = chunk.sort_values("rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(7.6, max(3.0, 0.28 * len(chunk))))
    ax.barh(chunk[group_col].astype(str), chunk["rmse"], color="#55a868", alpha=0.9)
    for y, (rmse, n) in enumerate(zip(chunk["rmse"], chunk["n_samples"])):
        ax.text(rmse, y, f" n={int(n)}", va="center", fontsize=7)
    ax.set_xlabel("RMSE (µg/m³)")
    ax.set_title(f"{model}: {title}")
    _save(fig, path)


def figure_model_comparison(summary: pd.DataFrame, scheme: str, path: Path) -> None:
    plt = _mpl()
    chunk = summary[summary["scheme"] == scheme].sort_values("rmse_mean")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.arange(len(chunk))
    lower = chunk["rmse_mean"] - chunk["rmse_ci95_low"]
    upper = chunk["rmse_ci95_high"] - chunk["rmse_mean"]
    ax.bar(x, chunk["rmse_mean"], yerr=[lower, upper], capsize=4, color="#4c72b0", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(chunk["model"], rotation=20, ha="right")
    ax.set_ylabel("Fold-mean RMSE (µg/m³)")
    ax.set_title(f"{scheme} folds: RMSE with 95% CI (n_folds={int(chunk['n_folds'].max())})")
    _save(fig, path)
