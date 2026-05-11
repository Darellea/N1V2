from __future__ import annotations

"""Tests for ``ml/training/evaluator.py``."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from ml.training.evaluator import ModelEvaluator, RegimeMetrics, SignalMetrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_N_FEATURES: int = 21
_N_SAMPLES: int = 200
_RANDOM_STATE: int = 42


def _fitted_regime_model() -> RandomForestClassifier:
    """Train a simple RandomForest on synthetic regime data.

    Returns:
        A fitted classifier with 4-class regime labels.
    """
    rng = np.random.RandomState(_RANDOM_STATE)
    X = rng.randn(_N_SAMPLES, _N_FEATURES).astype(np.float32)
    y = rng.randint(0, 4, size=_N_SAMPLES).astype(np.int32)
    model = RandomForestClassifier(
        n_estimators=10, max_depth=4, random_state=_RANDOM_STATE,
    )
    model.fit(X, y)
    return model


def _fitted_signal_model() -> RandomForestClassifier:
    """Train a simple RandomForest on synthetic signal data.

    Returns:
        A fitted classifier with binary signal labels.
    """
    rng = np.random.RandomState(_RANDOM_STATE)
    X = rng.randn(_N_SAMPLES, _N_FEATURES).astype(np.float32)
    y = rng.randint(0, 2, size=_N_SAMPLES).astype(np.int32)
    model = RandomForestClassifier(
        n_estimators=10, max_depth=4, random_state=_RANDOM_STATE,
    )
    model.fit(X, y)
    return model


def _single_class_regime_model() -> RandomForestClassifier:
    """Train a classifier on data with only one regime class (all 0).

    Returns:
        A fitted classifier that will encounter a single-class test set.
    """
    rng = np.random.RandomState(_RANDOM_STATE)
    X = rng.randn(_N_SAMPLES, _N_FEATURES).astype(np.float32)
    y = np.zeros(_N_SAMPLES, dtype=np.int32)
    model = RandomForestClassifier(
        n_estimators=10, max_depth=4, random_state=_RANDOM_STATE,
    )
    model.fit(X, y)
    return model


def _single_class_signal_model() -> RandomForestClassifier:
    """Train a classifier on data with only one signal class (all 0).

    Returns:
        A fitted classifier that will encounter a single-class test set.
    """
    rng = np.random.RandomState(_RANDOM_STATE)
    X = rng.randn(_N_SAMPLES, _N_FEATURES).astype(np.float32)
    y = np.zeros(_N_SAMPLES, dtype=np.int32)
    model = RandomForestClassifier(
        n_estimators=10, max_depth=4, random_state=_RANDOM_STATE,
    )
    model.fit(X, y)
    return model


def _test_data(n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic test features and labels.

    Args:
        n: Number of test samples.

    Returns:
        ``(X_test, y_test)`` tuple with random data.
    """
    rng = np.random.RandomState(_RANDOM_STATE + 1)
    X = rng.randn(n, _N_FEATURES).astype(np.float32)
    y = rng.randint(0, 2, size=n).astype(np.int32)
    return X, y


def _regime_test_data(n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic 4-class test features and labels.

    Args:
        n: Number of test samples.

    Returns:
        ``(X_test, y_test)`` tuple with 4-class regime labels.
    """
    rng = np.random.RandomState(_RANDOM_STATE + 1)
    X = rng.randn(n, _N_FEATURES).astype(np.float32)
    y = rng.randint(0, 4, size=n).astype(np.int32)
    return X, y


# ---------------------------------------------------------------------------
# Tests — RegimeMetrics frozen
# ---------------------------------------------------------------------------


class TestRegimeMetrics:
    """Tests for the ``RegimeMetrics`` frozen dataclass."""

    def test_regime_metrics_frozen(self) -> None:
        """Verify ``RegimeMetrics`` cannot be mutated after creation."""
        metrics = RegimeMetrics(
            accuracy=0.85,
            roc_auc_ovr=0.75,
            class_distribution={0: 10, 1: 10, 2: 10, 3: 10},
            test_samples=40,
        )
        with pytest.raises(FrozenInstanceError):
            metrics.accuracy = 0.9  # type: ignore[misc]

    def test_class_distribution_keys_are_plain_int(self) -> None:
        """``class_distribution`` keys and values are plain Python ``int``."""
        metrics = RegimeMetrics(
            accuracy=0.85,
            roc_auc_ovr=0.75,
            class_distribution={0: 10, 1: 10, 2: 10, 3: 10},
            test_samples=40,
        )
        for k, v in metrics.class_distribution.items():
            assert type(k) is int, f"key {k!r} is {type(k).__name__}, expected int"
            assert type(v) is int, f"value {v!r} is {type(v).__name__}, expected int"

    def test_metrics_values_are_plain_float(self) -> None:
        """``accuracy`` and ``roc_auc_ovr`` are plain Python ``float``."""
        metrics = RegimeMetrics(
            accuracy=0.85,
            roc_auc_ovr=0.75,
            class_distribution={0: 10, 1: 10, 2: 10, 3: 10},
            test_samples=40,
        )
        assert type(metrics.accuracy) is float
        assert type(metrics.roc_auc_ovr) is float
        assert type(metrics.test_samples) is int


# ---------------------------------------------------------------------------
# Tests — SignalMetrics frozen
# ---------------------------------------------------------------------------


class TestSignalMetrics:
    """Tests for the ``SignalMetrics`` frozen dataclass."""

    def test_signal_metrics_frozen(self) -> None:
        """Verify ``SignalMetrics`` cannot be mutated after creation."""
        metrics = SignalMetrics(
            accuracy=0.85,
            roc_auc=0.75,
            positive_rate=0.5,
            test_samples=40,
        )
        with pytest.raises(FrozenInstanceError):
            metrics.accuracy = 0.9  # type: ignore[misc]

    def test_metrics_values_are_plain_float(self) -> None:
        """All float fields in ``SignalMetrics`` are plain Python ``float``."""
        metrics = SignalMetrics(
            accuracy=0.85,
            roc_auc=0.75,
            positive_rate=0.5,
            test_samples=40,
        )
        assert type(metrics.accuracy) is float
        assert type(metrics.roc_auc) is float
        assert type(metrics.positive_rate) is float
        assert type(metrics.test_samples) is int


# ---------------------------------------------------------------------------
# Tests — ModelEvaluator
# ---------------------------------------------------------------------------


class TestModelEvaluator:
    """Tests for the ``ModelEvaluator`` class."""

    def test_evaluate_regime_returns_accuracy_and_roc_auc(self) -> None:
        """``evaluate_regime()`` returns nonzero accuracy and ROC-AUC."""
        model = _fitted_regime_model()
        X_test, y_test = _regime_test_data()

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate_regime(model, X_test, y_test)

        assert 0.0 <= metrics.accuracy <= 1.0
        assert 0.0 <= metrics.roc_auc_ovr <= 1.0
        assert metrics.test_samples == len(X_test)

    def test_evaluate_signal_returns_accuracy_and_roc_auc(self) -> None:
        """``evaluate_signal()`` returns nonzero accuracy and ROC-AUC."""
        model = _fitted_signal_model()
        X_test, y_test = _test_data()

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate_signal(model, X_test, y_test)

        assert 0.0 <= metrics.accuracy <= 1.0
        assert 0.0 <= metrics.roc_auc <= 1.0
        assert metrics.test_samples == len(X_test)

    def test_evaluate_regime_class_distribution_sums_to_test_samples(self) -> None:
        """``class_distribution`` values sum to ``test_samples``."""
        model = _fitted_regime_model()
        X_test, y_test = _regime_test_data()

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate_regime(model, X_test, y_test)

        total = sum(metrics.class_distribution.values())
        assert total == metrics.test_samples, (
            f"class_distribution sums to {total}, expected {metrics.test_samples}"
        )

    def test_evaluate_signal_positive_rate_in_range(self) -> None:
        """``positive_rate`` is between 0.0 and 1.0."""
        model = _fitted_signal_model()
        X_test, y_test = _test_data()

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate_signal(model, X_test, y_test)

        assert 0.0 <= metrics.positive_rate <= 1.0

    def test_evaluate_regime_single_class_skips_roc_auc(self) -> None:
        """When test set has one class, ``roc_auc_ovr`` is ``0.0``."""
        model = _single_class_regime_model()
        X_test, y_test = _regime_test_data(n=40)
        # Override y_test to have only class 0
        y_test = np.zeros(len(y_test), dtype=np.int32)

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate_regime(model, X_test, y_test)

        assert metrics.roc_auc_ovr == 0.0
        assert metrics.accuracy > 0.0  # model should predict majority class

    def test_evaluate_signal_single_class_skips_roc_auc(self) -> None:
        """When test set has one class, ``roc_auc`` is ``0.0``."""
        model = _single_class_signal_model()
        X_test, y_test = _test_data(n=40)
        # Override y_test to have only class 0
        y_test = np.zeros(len(y_test), dtype=np.int32)

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate_signal(model, X_test, y_test)

        assert metrics.roc_auc == 0.0
        assert metrics.accuracy > 0.0  # model should predict majority class
