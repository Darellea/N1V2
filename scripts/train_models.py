from __future__ import annotations

"""Standalone CLI entry point for training regime classifier and signal filter models.

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --timeframe 4h
    python scripts/train_models.py --data-dir historical_data --models-dir models

This script:
    1. Builds a TrainingDataset from parquet files
    2. Trains both models via ModelTrainer
    3. Evaluates both models via ModelEvaluator on held-out test split
    4. Logs a structured summary of results
    5. Exits with code 0 on success, 1 on any failure
"""

import argparse
import sys
from pathlib import Path

import joblib  # type: ignore[import-untyped]
import structlog
from sklearn.model_selection import train_test_split  # type: ignore[import-untyped]

from ml.training.dataset import DatasetBuilder, TrainingDataset
from ml.training.evaluator import ModelEvaluator
from ml.training.manifest import build_artifact_manifest, write_manifest
from ml.training.trainer import ModelTrainer

logger = structlog.get_logger(__name__)

_TRAIN_TEST_SPLIT: float = 0.2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train regime classifier and signal filter models.",
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        default="1h",
        help="Timeframe string for parquet file matching (default: '1h')",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="historical_data",
        help="Directory containing parquet files (default: 'historical_data')",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory for saving trained model artifacts (default: 'models')",
    )
    return parser.parse_args()


def _resolve_path(relative: str) -> str:
    """Resolve a relative path from the project root.

    The project root is two directories up from ``scripts/`` (i.e.
    ``Path(__file__).parent.parent``).
    """
    return str((Path(__file__).parent.parent / relative).resolve())


def main() -> None:
    args = _parse_args()

    # Resolve paths relative to project root
    data_dir = _resolve_path(args.data_dir)
    models_dir = _resolve_path(args.models_dir)

    # ── Step 1: Build dataset ──────────────────────────────────────────
    logger.info(
        "script_dataset_build_started",
        timeframe=args.timeframe,
        data_dir=data_dir,
    )

    builder = DatasetBuilder(data_dir=data_dir)
    dataset: TrainingDataset = builder.build(timeframe=args.timeframe)

    if dataset.sample_count == 0:
        logger.error(
            "training_aborted",
            reason="DatasetBuilder returned zero usable samples",
            timeframe=args.timeframe,
            data_dir=data_dir,
        )
        sys.exit(1)

    logger.info(
        "script_dataset_build_complete",
        sample_count=dataset.sample_count,
        symbol_count=dataset.symbol_count,
        timeframe=dataset.timeframe,
    )

    # ── Step 2: Train models ───────────────────────────────────────────
    trainer = ModelTrainer(models_dir=models_dir)
    result = trainer.train(dataset)

    logger.info(
        "script_training_complete",
        regime_classifier_path=result.regime_classifier_path,
        signal_filter_path=result.signal_filter_path,
        regime_train_samples=result.regime_train_samples,
        signal_train_samples=result.signal_train_samples,
    )

    # ── Step 3: Evaluate models ────────────────────────────────────────
    # Reconstruct test split using the same logic as ModelTrainer
    # (train_test_split with shuffle=False, test_size=0.2).
    _, X_reg_test, _, y_reg_test = train_test_split(
        dataset.features,
        dataset.regime_labels,
        test_size=_TRAIN_TEST_SPLIT,
        shuffle=False,
    )
    _, X_sig_test, _, y_sig_test = train_test_split(
        dataset.features,
        dataset.signal_labels,
        test_size=_TRAIN_TEST_SPLIT,
        shuffle=False,
    )

    # Load saved artifacts
    regime_artifact = joblib.load(result.regime_classifier_path)
    signal_artifact = joblib.load(result.signal_filter_path)
    regime_model = regime_artifact["model"]
    signal_model = signal_artifact["model"]

    evaluator = ModelEvaluator()
    regime_metrics = evaluator.evaluate_regime(regime_model, X_reg_test, y_reg_test)
    signal_metrics = evaluator.evaluate_signal(signal_model, X_sig_test, y_sig_test)

    # ── Step 4: Write provenance manifests (sidecars) ─────────────────
    # One JSON per artifact — hash, git commit, config, data source, metrics.
    # Failures here must not fail training; manifests are auxiliary.
    try:
        # Use the builder's config if present, else load default config best-effort
        cfg = getattr(builder, "_config", None)
        if cfg is None:
            try:
                from infrastructure.config.loader import load_config

                cfg = load_config()
            except Exception:
                cfg = None

        for name, path in (
            ("regime_classifier", result.regime_classifier_path),
            ("signal_filter", result.signal_filter_path),
        ):
            manifest = build_artifact_manifest(
                artifact_path=path,
                artifact_name=name,
                config=cfg,
                dataset=dataset,
                data_dir=data_dir,
                timeframe=args.timeframe,
                regime_metrics=regime_metrics,
                signal_metrics=signal_metrics,
            )
            manifest_path = str(Path(path).parent / f"{name}.manifest.json")
            write_manifest(manifest, manifest_path)
    except Exception as exc:  # noqa: BLE001 — manifest is best-effort
        logger.warning("model_manifest_write_failed", error=str(exc))

    # ── Step 5: Log structured summary ─────────────────────────────────
    logger.info(
        "training_summary",
        timeframe=args.timeframe,
        sample_count=dataset.sample_count,
        symbol_count=dataset.symbol_count,
        regime_accuracy=regime_metrics.accuracy,
        regime_roc_auc=regime_metrics.roc_auc_ovr,
        signal_accuracy=signal_metrics.accuracy,
        signal_roc_auc=signal_metrics.roc_auc,
        regime_model_path=result.regime_classifier_path,
        signal_model_path=result.signal_filter_path,
    )

    logger.info(
        "script_training_success",
        training_timestamp=result.training_timestamp,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("training_aborted", reason="Unexpected error during training")
        sys.exit(1)