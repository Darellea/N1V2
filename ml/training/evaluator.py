from __future__ import annotations

"""Model evaluation utilities for offline training.

Never called during LIVE or PAPER trading — training is offline only.
"""

import asyncio
from typing import Any

import numpy as np
import structlog
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from infrastructure.exceptions import MLError
from ml.training.dataset import TrainingDataset

logger = structlog.get_logger(__name__)


class ModelEvaluator:
    """Evaluates trained models against a held-out or validation dataset."""

    MIN_SAMPLES_FOR_EVALUATION = 10

    async def evaluate_regime(
        self, model: RandomForestClassifier, dataset: TrainingDataset
    ) -> dict[str, Any]:
        """Evaluate a regime classifier.

        Args:
            model: Trained classifier.
            dataset: Evaluation dataset.

        Returns:
            Dict with ``accuracy``, ``f1_macro``, and ``f1_per_class``.

        Raises:
            MLError: If dataset has fewer than 10 samples.
        """
        if dataset.n_samples < self.MIN_SAMPLES_FOR_EVALUATION:
            raise MLError(
                f"ModelEvaluator: dataset has {dataset.n_samples} samples, "
                f"minimum {self.MIN_SAMPLES_FOR_EVALUATION} required",
                retryable=False,
            )

        def _evaluate() -> tuple[float, float, dict[str, float]]:
            y_pred = model.predict(dataset.X)
            acc = float(accuracy_score(dataset.y, y_pred))
            f1_macro = float(f1_score(dataset.y, y_pred, average="macro", zero_division=0))

            # Per-class F1
            unique_classes = sorted(set(int(v) for v in dataset.y))
            f1_per_class: dict[str, float] = {}
            for cls in unique_classes:
                cls_mask = dataset.y == cls
                pred_mask = y_pred == cls
                tp = float(np.sum(cls_mask & pred_mask))
                fp = float(np.sum(~cls_mask & pred_mask))
                fn = float(np.sum(cls_mask & ~pred_mask))
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * precision * recall_val / (precision + recall_val) if (precision + recall_val) > 0 else 0.0
                f1_per_class[str(cls)] = round(f1, 4)

            return acc, f1_macro, f1_per_class

        acc, f1_macro, f1_per_class = await asyncio.to_thread(_evaluate)

        logger.info(
            "regime_evaluation_complete",
            accuracy=round(acc, 4),
            f1_macro=round(f1_macro, 4),
            f1_per_class=f1_per_class,
        )

        return {
            "accuracy": acc,
            "f1_macro": f1_macro,
            "f1_per_class": f1_per_class,
        }

    async def evaluate_signal_filter(
        self, model: GradientBoostingClassifier, dataset: TrainingDataset
    ) -> dict[str, float]:
        """Evaluate a signal filter model.

        Args:
            model: Trained classifier.
            dataset: Evaluation dataset.

        Returns:
            Dict with ``roc_auc``, ``precision``, ``recall``, ``f1``.

        Raises:
            MLError: If dataset has fewer than 10 samples.
        """
        if dataset.n_samples < self.MIN_SAMPLES_FOR_EVALUATION:
            raise MLError(
                f"ModelEvaluator: dataset has {dataset.n_samples} samples, "
                f"minimum {self.MIN_SAMPLES_FOR_EVALUATION} required",
                retryable=False,
            )

        def _evaluate() -> tuple[float, float, float, float]:
            y_pred = model.predict(dataset.X)
            try:
                y_proba = model.predict_proba(dataset.X)[:, 1]
                roc_auc = float(roc_auc_score(dataset.y, y_proba))
            except ValueError as exc:
                raise MLError(
                    f"roc_auc_score failed: {exc}",
                    retryable=False,
                ) from exc

            precision = float(precision_score(dataset.y, y_pred, zero_division=0))
            recall = float(recall_score(dataset.y, y_pred, zero_division=0))
            f1 = float(f1_score(dataset.y, y_pred, zero_division=0))

            return roc_auc, precision, recall, f1

        roc_auc, precision, recall, f1 = await asyncio.to_thread(_evaluate)

        logger.info(
            "signal_filter_evaluation_complete",
            roc_auc=round(roc_auc, 4),
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
        )

        return {
            "roc_auc": roc_auc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }