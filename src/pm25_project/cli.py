"""Command-line entry points for the Part 1 data pipeline.

Commands:
    validate-config    Validate the project configuration.
    audit              Read, validate, clean and audit the source CSV.
    eda                Write exploratory tables and figures from the cleaned panel.
    folds              Reserve the future holdout and write temporal/spatial folds.
    sequence-coverage  Measure seven-day sequence availability against the folds.
    lead-lag           Correlate PM2.5 with environmental variables across day lags.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .config import load_config, validate_config
from .data_audit import run_audit
from .eda import promote_figures, run_eda
from .final_pipeline import run_submission
from .lead_lag import lead_lag_table
from .sequence_audit import sequence_coverage_table
from .splits import save_folds


def _load(args: argparse.Namespace) -> tuple[dict, Path]:
    cfg, root = load_config(args.config)
    validate_config(cfg)
    return cfg, root


def _results_dir(cfg: dict, root: Path) -> Path:
    return root / cfg["paths"]["results_root"] / cfg["project"].get("group_id", "")


def _read_clean(cfg: dict, root: Path) -> pd.DataFrame:
    path = root / "data" / "processed" / "cleaned_daily.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Cleaned panel not found: {path}. Run `python -m pm25_project.cli audit` first."
        )
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


def cmd_validate_config(args: argparse.Namespace) -> int:
    _load(args)
    print("Configuration valid")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    cfg, root = _load(args)
    clean, provenance = run_audit(cfg)
    cleaning = provenance["cleaning"]
    print(
        f"Cleaned {cleaning['input_rows']:,} -> {cleaning['clean_rows']:,} rows; "
        f"{provenance['station_count']} stations; "
        f"{provenance['date_min'][:10]} to {provenance['date_max'][:10]}"
    )
    print(f"Wrote {root / 'data' / 'processed' / 'cleaned_daily.csv'}")
    return 0


def cmd_eda(args: argparse.Namespace) -> int:
    cfg, root = _load(args)
    frame = _read_clean(cfg, root)
    results = _results_dir(cfg, root)
    run_eda(frame, cfg)
    promote_figures(results / "figures", root / "figures")
    print(f"Wrote EDA tables under {results} and figures under {root / 'figures'}")
    return 0


def cmd_folds(args: argparse.Namespace) -> int:
    cfg, root = _load(args)
    frame = _read_clean(cfg, root)
    definitions = save_folds(frame, cfg)
    temporal = definitions["folds_temporal.json"]
    holdout = definitions["future_holdout.json"]
    print(
        f"Wrote {len(temporal['folds'])} temporal folds to {root / 'folds'}; "
        f"holdout starts {holdout['holdout_start'][:10]} "
        f"({holdout['n_holdout_dates']} dates, reserved)"
    )
    return 0


def cmd_sequence_coverage(args: argparse.Namespace) -> int:
    cfg, root = _load(args)
    frame = _read_clean(cfg, root)
    table = sequence_coverage_table(frame, cfg)
    results = _results_dir(cfg, root)
    print(table.head(12).to_string(index=False))
    print(f"Wrote {results / 'lookback_coverage.csv'}")
    return 0


def cmd_lead_lag(args: argparse.Namespace) -> int:
    cfg, root = _load(args)
    frame = _read_clean(cfg, root)
    results = _results_dir(cfg, root)
    holdout_path = results / "future_holdout.json"
    if not holdout_path.is_file():
        raise FileNotFoundError(
            f"Holdout definition not found: {holdout_path}. Run `python -m pm25_project.cli folds` first."
        )
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    development = frame.iloc[holdout["development_indices"]].reset_index(drop=True)
    max_lag = int(cfg["project"].get("lead_lag_days", 7))
    min_pairs = int(cfg["project"].get("lead_lag_min_pairs", 30))
    detail, summary = lead_lag_table(development, max_lag=max_lag, min_pairs=min_pairs)
    results.mkdir(parents=True, exist_ok=True)
    detail.to_csv(results / "lead_lag_pm25.csv", index=False)
    summary.to_csv(results / "lead_lag_summary.csv", index=False)
    estimable = summary[summary["n_stations"] > 0]
    print(f"Development rows: {len(development):,}")
    print(f"Estimable lags (>= {min_pairs} aligned pairs): {estimable['lag_days'].min()} to {estimable['lag_days'].max()}")
    print(f"Stations per estimable lag: {estimable['n_stations'].min()} to {estimable['n_stations'].max()}")
    print(f"Wrote {results / 'lead_lag_pm25.csv'} and {results / 'lead_lag_summary.csv'}")
    return 0


def cmd_final(args: argparse.Namespace) -> int:
    cfg, root = _load(args)
    out_root = Path(args.out).resolve() if args.out else None
    models = [m.strip() for m in args.models.split(",")] if args.models else None
    artifacts = run_submission(
        cfg, root, out_root=out_root, max_epochs=args.max_epochs, patience=args.patience,
        models=models, importance_repeats=args.importance_repeats,
        sensitivity_cnn=args.sensitivity_cnn, make_report=not args.no_report,
    )
    summary = artifacts["summary"]
    print(f"Selected model (temporal fold-mean RMSE): {artifacts['selected_model']}")
    print(summary[summary["scheme"] == "temporal"][
        ["model", "n_folds", "rmse_mean", "rmse_ci95_low", "rmse_ci95_high"]].to_string(index=False))
    print("Holdout NOT evaluated by this command (previously accessed; no flag re-enables it here).")
    print(f"Wrote final-submission artifacts under {artifacts['out_dir']}")
    if artifacts.get("report"):
        print(f"Report + slides: {artifacts['report']}")
    print(f"Total runtime: {artifacts['total_runtime_seconds']:.1f} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pm25_project.cli",
        description="Part 1 PM2.5 data audit, EDA and fold preparation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = {
        "validate-config": (cmd_validate_config, "Validate src/configs/project.yaml."),
        "audit": (cmd_audit, "Read, validate, clean and audit the configured source CSV."),
        "eda": (cmd_eda, "Write exploratory tables and figures from the cleaned panel."),
        "folds": (cmd_folds, "Reserve the future holdout and write fold definitions."),
        "sequence-coverage": (cmd_sequence_coverage, "Check seven-day coverage against the folds."),
        "lead-lag": (cmd_lead_lag, "Correlate PM2.5 with environmental variables across day lags."),
    }
    for name, (function, help_text) in commands.items():
        subparser = subparsers.add_parser(name, help=help_text)
        subparser.add_argument(
            "--config",
            default="src/configs/project.yaml",
            help="Path to project.yaml (default: src/configs/project.yaml).",
        )
        subparser.set_defaults(func=function)
    final = subparsers.add_parser(
        "final",
        help="Run the CNN-LSTM-only final-submission pipeline, analyses and report.",
    )
    final.add_argument("--config", default="src/configs/project.yaml",
                       help="Path to project.yaml (default: src/configs/project.yaml).")
    final.add_argument("--max-epochs", type=int, default=100, help="Maximum CNN-LSTM epochs.")
    final.add_argument("--patience", type=int, default=10, help="Early-stopping patience.")
    final.add_argument("--out", default=None,
                       help="Override the output directory (default results/part_2_cnn_lstm_only).")
    final.add_argument("--models", default=None,
                       help="Optional model scope; only cnn_lstm is accepted.")
    final.add_argument("--importance-repeats", type=int, default=10,
                       help="Permutation-importance repeats per feature.")
    final.add_argument("--sensitivity-cnn", action="store_true",
                       help="Include the CNN-LSTM in the training-size sensitivity study (slow).")
    final.add_argument("--no-report", action="store_true",
                       help="Skip rendering the technical-report PDF and the oral-presentation deck.")
    final.set_defaults(func=cmd_final)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
