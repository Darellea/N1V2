from __future__ import annotations

"""Offline model trainers for regime classification and signal filtering.

Never called during LIVE or PAPER trading — training is offline only.
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import structlog
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from infrastructure.config.models import N1V2Config
from ml.features.engineer import FeatureEngineer
from ml.training.dataset import TrainingDataset

logger = structlog.get_logger(__name__)


class RegimeTrainer:
    """Trains a ``RandomForestClassifier`` for regime detection."""

    def __init__(self, config: N1V2Config) -> None:
        self._config = config

    async def train(self, dataset: TrainingDataset) -> RandomForestClassifier:
        """Train a regime classifier.

        Args:
            dataset: Labelled training data.

        Returns:
            The trained ``RandomForestClassifier``.
        """
        logger.info(
            "regime_trainer_start",
            n_samples=dataset.n_samples,
            n_features=dataset.n_features,
        )

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight="balanced",
        )

        def _fit() -> RandomForestClassifier:
            model.fit(dataset.X, dataset.y)
            return model

        start = datetime.now(timezone.utc)
        trained = await asyncio.to_thread(_fit)
        duration = (datetime.now(timezone.utc) - start).total_seconds()

        # Save artifact with metadata
        model_dir = self._config.ml.model_dir
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "regime_model.joblib"

        artifact = {
            "model": trained,
            "model_version": datetime.now(timezone.utc).isoformat(),
            "feature_names": FeatureEngineer.feature_names,
        }

        await asyncio.to_thread(joblib.dump, artifact, str(model_path))

        logger.info(
            "regime_trainer_done",
            duration_seconds=round(duration, 3),
            n_samples=dataset.n_samples,
            model_path=str(model_path),
        )

        return trained


class SignalFilterTrainer:
    """Trains a ``GradientBoostingClassifier`` for signal confidence scoring."""

    def __init__(self, config: N1V2Config) -> None:
        self._config = config

    async def train(self, dataset: TrainingDataset) -> GradientBoostingClassifier:
        """Train a signal filter.

        Args:
            dataset: Labelled training data.

        Returns:
            The trained ``GradientBoostingClassifier``.
        """
        logger.info(
            "signal_filter_trainer_start",
            n_samples=dataset.n_samples,
            n_features=dataset.n_features,
        )

        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=4,
            random_state=42,
        )

        def _fit() -> GradientBoostingClassifier:
            model.fit(dataset.X, dataset.y)
            return model

        start = datetime.now(timezone.utc)
        trained = await asyncio.to_thread(_fit)
        duration = (datetime.now(timezone.utc) - start).total_seconds()

        # Save artifact with metadata
        model_dir = self._config.ml.model_dir
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "signal_filter_model.joblib"

        artifact = {
            "model": trained,
            "model_version": datetime.now(timezone.utc).isoformat(),
            "feature_names": FeatureEngineer.feature_names,
        }

        await asyncio.to_thread(joblib.dump, artifact, str(model_path))

        logger.info(
            "signal_filter_trainer_done",
            duration_seconds=round(duration, 3),
            n_samples=dataset.n_samples,
            model_path=str(model_path),
        )

        return trained