from __future__ import annotations

"""Model training pipeline for the signal filter.

This module provides the ``TrainingResult`` frozen dataclass and
``ModelTrainer`` class for fitting a scikit-learn RandomForest model
on a ``TrainingDataset`` and serialising the fitted artifact as a
joblib dump.

The regime classifier RF was retired (serving uses a direct
ADX/volatility rule — see ``ml/models/regime.py`` — and no comparison
harness exists, so training it was pure wasted compute/storage).
Its historical artifact is left on disk, untouched.

Training is offline only — never imported during LIVE or PAPER trading.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import structlog
from sklearn.ensemble import RandomForestClassifier

from ml.training.dataset import TrainingDataset

logger = structlog.get_logger(__name__)

_TRAIN_TEST_SPLIT: float = 0.2


@dataclass(frozen=True)
class TrainingResult:
    """Frozen container for the output of a training run.

    Attributes:
        signal_filter_path: Absolute path to the saved
            ``signal_filter.joblib`` artifact.
        signal_train_samples: Number of training samples used for the
            signal filter.
        training_timestamp: ISO 8601 UTC timestamp of when training
            completed.
    """

    signal_filter_path: str
    signal_train_samples: int
    training_timestamp: str


class ModelTrainer:
    """Fits and serialises the signal-filter Random Forest model.

    The training pipeline:

    1. Validates the dataset is non-empty.
    2. Consumes ``DatasetBuilder``'s per-symbol 80/20 train/test split
       (temporal order preserved; see ``TrainingDataset``).
    3. Fits ``_train_signal_filter()`` on the train split.
    4. Saves the fitted model via ``_save_artifact()``.
    5. Returns a ``TrainingResult`` with path and metadata.

    Evaluation metrics are the responsibility of ``ModelEvaluator``
    (Phase 3) — only sample counts are logged here.
    """

    def __init__(self, models_dir: str = "models") -> None:
        """Initialise the trainer.

        Args:
            models_dir: Directory under which joblib artifacts are saved.
                Created automatically if it does not exist.
        """
        self._models_dir = Path(models_dir)
        self._models_dir.mkdir(parents=True, exist_ok=True)

    def train(self, dataset: TrainingDataset) -> TrainingResult:
        """Run the full training pipeline.

        Args:
            dataset: A validated ``TrainingDataset`` with features and
                labels.

        Returns:
            A ``TrainingResult`` with the path to the saved artifact and
            metadata.

        Raises:
            ValueError: If ``dataset.sample_count`` is zero.
        """
        if dataset.sample_count == 0:
            raise ValueError("Dataset is empty — cannot train")

        logger.info(
            "training_started",
            sample_count=dataset.sample_count,
            symbol_count=dataset.symbol_count,
            timeframe=dataset.timeframe,
        )

        # ── Signal filter ──────────────────────────────────────────────
        # Per-symbol split already applied by DatasetBuilder
        signal_model = self._train_signal_filter(
            dataset.features_train, dataset.signal_labels_train,
        )

        logger.info(
            "model_trained",
            model_name="signal_filter",
            train_samples=len(dataset.features_train),
            test_samples=len(dataset.features_test),
        )

        signal_path = self._save_artifact(signal_model, "signal_filter")

        return TrainingResult(
            signal_filter_path=signal_path,
            signal_train_samples=len(dataset.signal_labels_train),
            training_timestamp=datetime.now(UTC).isoformat(),
        )

    def _train_signal_filter(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> RandomForestClassifier:
        """Fit a Random Forest for signal quality scoring.

        ``class_weight="balanced"`` is used to handle the expected class
        imbalance (most bars are not tradeable signals).

        Args:
            X_train: Training feature matrix, shape ``(N, 21)``.
            y_train: Training signal labels, shape ``(N,)``.

        Returns:
            A fitted ``RandomForestClassifier``.
        """
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )
        model.fit(X_train, y_train)
        return model

    def _save_artifact(
        self,
        model: RandomForestClassifier,
        name: str,
    ) -> str:
        """Serialise a fitted model as a joblib artifact.

        The artifact is a dict with keys:
            - ``"model"``: the fitted ``RandomForestClassifier``.
            - ``"model_version"``: ISO 8601 UTC timestamp of save time.

        Args:
            model: A fitted scikit-learn estimator.
            name: Base name for the file (e.g. ``"signal_filter"``).
                The extension ``.joblib`` is appended automatically.

        Returns:
            Absolute path string of the saved file.
        """
        artifact = {
            "model": model,
            "model_version": datetime.now(UTC).isoformat(),
        }
        path = str((self._models_dir / f"{name}.joblib").resolve())
        joblib.dump(artifact, path)

        logger.info(
            "artifact_saved",
            model_name=name,
            path=path,
        )
        return path