from __future__ import annotations

"""Evaluation metrics for regime classifier and signal filter models.

This module provides the ``RegimeMetrics`` and ``SignalMetrics`` frozen
dataclasses for holding evaluation results, and the ``ModelEvaluator``
class for computing metrics from fitted models and held-out test data.

Evaluation is offline only — never imported during LIVE or PAPER trading.
"""

from dataclasses import dataclass

import numpy as np
import structlog
from sklearn.metrics import accuracy_score, roc_auc_score

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class RegimeMetrics:
    """Frozen container for regime classifier evaluation results.

    Attributes:
        accuracy: Test-set accuracy (fraction correctly classified).
        roc_auc_ovr: Multiclass ROC-AUC (one-vs-rest). Set to ``0.0``
            when the test set contains only one unique class.
        class_distribution: Mapping from regime label (``int``) to
            count (``int``) in the test set.
        test_samples: Number of test samples evaluated.
    """

    accuracy: float
    roc_auc_ovr: float
    class_distribution: dict[int, int]
    test_samples: int


@dataclass(frozen=True)
class SignalMetrics:
    """Frozen container for signal filter evaluation results.

    Attributes:
        accuracy: Test-set accuracy (fraction correctly classified).
        roc_auc: Binary ROC-AUC score. Set to ``0.0`` when the test set
            contains only one unique class.
        positive_rate: Fraction of positive class (label=1) in the test
            set.
        test_samples: Number of test samples evaluated.
    """

    accuracy: float
    roc_auc: float
    positive_rate: float
    test_samples: int


class ModelEvaluator:
    """Computes evaluation metrics for trained ML models.

    Provides two evaluation methods, one for the regime classifier
    (multiclass) and one for the signal filter (binary).  Each method
    logs a summary of the evaluation via ``structlog``.
    """

    def evaluate_regime(
        self,
        model: object,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> RegimeMetrics:
        """Evaluate a fitted regime classifier on held-out test data.

        .. note::
            Dormant — retained as a generic offline utility only. The
            regime classifier RF was retired (no caller trains it anymore;
            serving uses a direct rule), so nothing invokes this method in
            the current pipeline.

        Args:
            model: A fitted scikit-learn estimator with ``.predict()``
                and ``.predict_proba()`` methods.
            X_test: Test feature matrix, shape ``(N, 21)``.
            y_test: Test regime labels, shape ``(N,)`` — values in
                ``{0, 1, 2, 3}``.

        Returns:
            A ``RegimeMetrics`` instance with computed metrics.

        Note:
            If the test set contains only one unique class,
            ``roc_auc_ovr`` is set to ``0.0`` and a warning is logged.
        """
        y_pred = model.predict(X_test)  # type: ignore[union-attr]
        accuracy = float(accuracy_score(y_test, y_pred))
        test_samples = len(y_test)

        unique_classes, counts = np.unique(y_test, return_counts=True)
        class_distribution: dict[int, int] = {
            int(k): int(v) for k, v in zip(unique_classes, counts)
        }

        try:
            y_prob = model.predict_proba(X_test)  # type: ignore[union-attr]
            roc_auc_ovr = float(
                roc_auc_score(y_test, y_prob, multi_class="ovr"),
            )
            if np.isnan(roc_auc_ovr):
                raise ValueError("NaN returned for single-class test set")
        except ValueError:
            roc_auc_ovr = 0.0
            logger.warning(
                "evaluator_roc_auc_skipped",
                model_name="regime_classifier",
                reason="single_class_in_test_set",
                test_samples=test_samples,
            )

        logger.info(
            "evaluation_complete",
            model_name="regime_classifier",
            accuracy=accuracy,
            roc_auc=roc_auc_ovr,
            test_samples=test_samples,
        )

        return RegimeMetrics(
            accuracy=accuracy,
            roc_auc_ovr=roc_auc_ovr,
            class_distribution=class_distribution,
            test_samples=test_samples,
        )

    def evaluate_signal(
        self,
        model: object,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> SignalMetrics:
        """Evaluate a fitted signal filter on held-out test data.

        Args:
            model: A fitted scikit-learn estimator with ``.predict()``
                and ``.predict_proba()`` methods.
            X_test: Test feature matrix, shape ``(N, 21)``.
            y_test: Test signal labels, shape ``(N,)`` — values in
                ``{0, 1}``.

        Returns:
            A ``SignalMetrics`` instance with computed metrics.

        Note:
            If the test set contains only one unique class,
            ``roc_auc`` is set to ``0.0`` and a warning is logged.
        """
        y_pred = model.predict(X_test)  # type: ignore[union-attr]
        accuracy = float(accuracy_score(y_test, y_pred))
        positive_rate = float(np.mean(y_test == 1))
        test_samples = len(y_test)

        try:
            y_prob = model.predict_proba(X_test)  # type: ignore[union-attr]
            if y_prob.shape[1] < 2:
                raise ValueError("Single class in test set")
            roc_auc = float(roc_auc_score(y_test, y_prob[:, 1]))
            if np.isnan(roc_auc):
                raise ValueError("NaN returned for single-class test set")
        except (ValueError, IndexError):
            roc_auc = 0.0
            logger.warning(
                "evaluator_roc_auc_skipped",
                model_name="signal_filter",
                reason="single_class_in_test_set",
                test_samples=test_samples,
            )

        logger.info(
            "evaluation_complete",
            model_name="signal_filter",
            accuracy=accuracy,
            roc_auc=roc_auc,
            test_samples=test_samples,
        )

        return SignalMetrics(
            accuracy=accuracy,
            roc_auc=roc_auc,
            positive_rate=positive_rate,
            test_samples=test_samples,
        )