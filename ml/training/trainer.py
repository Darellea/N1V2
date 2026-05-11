from __future__ import annotations

"""Model training pipeline for regime classifier and signal filter.

This module provides the ``TrainingResult`` frozen dataclass and
``ModelTrainer`` class for fitting scikit-learn RandomForest models
on a ``TrainingDataset`` and serialising the fitted artifacts as
joblib dumps.

Training is offline only — never imported during LIVE or PAPER trading.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import structlog
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from ml.training.dataset import TrainingDataset

logger = structlog.get_logger(__name__)

_TRAIN_TEST_SPLIT: float = 0.2


@dataclass(frozen=True)
class TrainingResult:
    """Frozen container for the output of a training run.

    Attributes:
        regime_classifier_path: Absolute path to the saved
            ``regime_classifier.joblib`` artifact.
        signal_filter_path: Absolute path to the saved
            ``signal_filter.joblib`` artifact.
        regime_train_samples: Number of training samples used for the
            regime classifier.
        signal_train_samples: Number of training samples used for the
            signal filter.
        training_timestamp: ISO 8601 UTC timestamp of when training
            completed.
    """

    regime_classifier_path: str
    signal_filter_path: str
    regime_train_samples: int
    signal_train_samples: int
    training_timestamp: str


class ModelTrainer:
    """Fits and serialises regime and signal-filter Random Forest models.

    The training pipeline:

    1. Validates the dataset is non-empty.
    2. Splits data into 80 % train / 20 % test (time-ordered,
       ``shuffle=False``).
    3. Fits ``_train_regime_classifier()`` and
       ``_train_signal_filter()``.
    4. Saves each fitted model via ``_save_artifact()``.
    5. Returns a ``TrainingResult`` with paths and metadata.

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
            A ``TrainingResult`` with paths to the saved artifacts and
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

        # ── Regime classifier ──────────────────────────────────────────
        X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
            dataset.features,
            dataset.regime_labels,
            test_size=_TRAIN_TEST_SPLIT,
            shuffle=False,
        )
        regime_model = self._train_regime_classifier(X_reg_train, y_reg_train)

        logger.info(
            "model_trained",
            model_name="regime_classifier",
            train_samples=len(X_reg_train),
            test_samples=len(X_reg_test),
        )

        regime_path = self._save_artifact(regime_model, "regime_classifier")

        # ── Signal filter ──────────────────────────────────────────────
        X_sig_train, X_sig_test, y_sig_train, y_sig_test = train_test_split(
            dataset.features,
            dataset.signal_labels,
            test_size=_TRAIN_TEST_SPLIT,
            shuffle=False,
        )
        signal_model = self._train_signal_filter(X_sig_train, y_sig_train)

        logger.info(
            "model_trained",
            model_name="signal_filter",
            train_samples=len(X_sig_train),
            test_samples=len(X_sig_test),
        )

        signal_path = self._save_artifact(signal_model, "signal_filter")

        return TrainingResult(
            regime_classifier_path=regime_path,
            signal_filter_path=signal_path,
            regime_train_samples=len(X_reg_train),
            signal_train_samples=len(X_sig_train),
            training_timestamp=datetime.now(UTC).isoformat(),
        )

    def _train_regime_classifier(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> RandomForestClassifier:
        """Fit a Random Forest for regime classification.

        Args:
            X_train: Training feature matrix, shape ``(N, 21)``.
            y_train: Training regime labels, shape ``(N,)``.

        Returns:
            A fitted ``RandomForestClassifier``.
        """
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        return model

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
            name: Base name for the file (e.g. ``"regime_classifier"``).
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