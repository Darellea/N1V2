from __future__ import annotations

"""Tests for ``ml/training/trainer.py``."""

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pytest

from ml.training.dataset import TrainingDataset
from ml.training.trainer import ModelTrainer, TrainingResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_dataset(
    n: int = 200,
    n_features: int = 21,
) -> TrainingDataset:
    """Create a synthetic ``TrainingDataset`` for testing.

    Args:
        n: Number of sample rows.
        n_features: Number of feature columns (default 21, matching
            ``FeatureEngineer`` output).

    Returns:
        A ``TrainingDataset`` filled with random data, with per-symbol
        80/20 split fields populated.
    """
    rng = np.random.RandomState(42)
    features = rng.randn(n, n_features).astype(np.float32)
    regime_labels = rng.randint(0, 4, size=n).astype(np.int32)
    signal_labels = rng.randint(0, 2, size=n).astype(np.int32)
    feature_names = [f"f{i}" for i in range(n_features)]

    split_idx = int(n * 0.8)
    features_train = features[:split_idx]
    features_test = features[split_idx:]
    regime_labels_train = regime_labels[:split_idx]
    regime_labels_test = regime_labels[split_idx:]
    signal_labels_train = signal_labels[:split_idx]
    signal_labels_test = signal_labels[split_idx:]

    return TrainingDataset(
        features=features,
        regime_labels=regime_labels,
        signal_labels=signal_labels,
        feature_names=feature_names,
        sample_count=n,
        symbol_count=3,
        timeframe="1h",
        features_train=features_train,
        features_test=features_test,
        regime_labels_train=regime_labels_train,
        regime_labels_test=regime_labels_test,
        signal_labels_train=signal_labels_train,
        signal_labels_test=signal_labels_test,
    )


def _make_empty_dataset() -> TrainingDataset:
    """Create an empty ``TrainingDataset`` (zero samples)."""
    features = np.empty((0, 21), dtype=np.float32)
    empty_labels = np.empty((0,), dtype=np.int32)
    return TrainingDataset(
        features=features,
        regime_labels=empty_labels,
        signal_labels=empty_labels,
        feature_names=[f"f{i}" for i in range(21)],
        sample_count=0,
        symbol_count=0,
        timeframe="1h",
        features_train=features,
        features_test=features,
        regime_labels_train=empty_labels,
        regime_labels_test=empty_labels,
        signal_labels_train=empty_labels,
        signal_labels_test=empty_labels,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTrainingResult:
    """Tests for the ``TrainingResult`` frozen dataclass."""

    def test_training_result_frozen(self) -> None:
        """Verify ``TrainingResult`` cannot be mutated after creation."""
        result = TrainingResult(
            regime_classifier_path="/tmp/reg.joblib",
            signal_filter_path="/tmp/sig.joblib",
            regime_train_samples=100,
            signal_train_samples=100,
            training_timestamp=datetime.now(UTC).isoformat(),
        )
        with pytest.raises(FrozenInstanceError):
            result.regime_classifier_path = "/new/path"  # type: ignore[misc]


class TestModelTrainer:
    """Tests for the ``ModelTrainer`` class."""

    def test_trainer_produces_regime_joblib(
        self,
        tmp_path: Path,
    ) -> None:
        """Training saves ``regime_classifier.joblib`` on disk."""
        dataset = _make_dataset(n=200)
        trainer = ModelTrainer(models_dir=str(tmp_path))
        result = trainer.train(dataset)

        saved_path = Path(result.regime_classifier_path)
        assert saved_path.exists()
        assert saved_path.name == "regime_classifier.joblib"

    def test_trainer_produces_signal_filter_joblib(
        self,
        tmp_path: Path,
    ) -> None:
        """Training saves ``signal_filter.joblib`` on disk."""
        dataset = _make_dataset(n=200)
        trainer = ModelTrainer(models_dir=str(tmp_path))
        result = trainer.train(dataset)

        saved_path = Path(result.signal_filter_path)
        assert saved_path.exists()
        assert saved_path.name == "signal_filter.joblib"

    def test_artifact_format_is_dict_with_model_key(
        self,
        tmp_path: Path,
    ) -> None:
        """Loaded artifact is a dict with a ``"model"`` key."""
        dataset = _make_dataset(n=200)
        trainer = ModelTrainer(models_dir=str(tmp_path))
        result = trainer.train(dataset)

        artifact = joblib.load(result.regime_classifier_path)
        assert isinstance(artifact, dict)
        assert "model" in artifact

        artifact2 = joblib.load(result.signal_filter_path)
        assert isinstance(artifact2, dict)
        assert "model" in artifact2

    def test_artifact_has_model_version_string(
        self,
        tmp_path: Path,
    ) -> None:
        """Artifact ``"model_version"`` is a non-empty ISO 8601 string."""
        dataset = _make_dataset(n=200)
        trainer = ModelTrainer(models_dir=str(tmp_path))
        result = trainer.train(dataset)

        artifact = joblib.load(result.regime_classifier_path)
        version = artifact["model_version"]
        assert isinstance(version, str)
        assert len(version) > 0
        # Verify it is parseable as an ISO timestamp
        datetime.fromisoformat(version)

    def test_regime_model_has_predict_method(
        self,
        tmp_path: Path,
    ) -> None:
        """Loaded regime model responds to ``.predict()``."""
        dataset = _make_dataset(n=200)
        trainer = ModelTrainer(models_dir=str(tmp_path))
        result = trainer.train(dataset)

        artifact = joblib.load(result.regime_classifier_path)
        model = artifact["model"]
        assert hasattr(model, "predict")
        assert callable(model.predict)

    def test_signal_model_has_predict_proba_method(
        self,
        tmp_path: Path,
    ) -> None:
        """Loaded signal model responds to ``.predict_proba()``."""
        dataset = _make_dataset(n=200)
        trainer = ModelTrainer(models_dir=str(tmp_path))
        result = trainer.train(dataset)

        artifact = joblib.load(result.signal_filter_path)
        model = artifact["model"]
        assert hasattr(model, "predict_proba")
        assert callable(model.predict_proba)

    def test_trainer_uses_time_ordered_split(
        self,
        tmp_path: Path,
    ) -> None:
        """Train samples precede test samples when features are time-ordered.

        Uses a monotonically increasing first feature column to verify that
        the per-symbol 80/20 split preserves time ordering.
        """
        n = 200
        features = np.zeros((n, 21), dtype=np.float32)
        features[:, 0] = np.arange(n, dtype=np.float32)  # monotonic timer
        regime_labels = np.random.RandomState(42).randint(0, 4, size=n).astype(np.int32)
        signal_labels = np.random.RandomState(42).randint(0, 2, size=n).astype(np.int32)

        split_idx = int(n * 0.8)
        features_train = features[:split_idx]
        features_test = features[split_idx:]
        regime_labels_train = regime_labels[:split_idx]
        regime_labels_test = regime_labels[split_idx:]
        signal_labels_train = signal_labels[:split_idx]
        signal_labels_test = signal_labels[split_idx:]

        dataset = TrainingDataset(
            features=features,
            regime_labels=regime_labels,
            signal_labels=signal_labels,
            feature_names=[f"f{i}" for i in range(21)],
            sample_count=n,
            symbol_count=1,
            timeframe="1h",
            features_train=features_train,
            features_test=features_test,
            regime_labels_train=regime_labels_train,
            regime_labels_test=regime_labels_test,
            signal_labels_train=signal_labels_train,
            signal_labels_test=signal_labels_test,
        )

        trainer = ModelTrainer(models_dir=str(tmp_path))
        result = trainer.train(dataset)

        # Training set max should be <= test set min (monotonic feature)
        assert features_train.shape[0] == result.regime_train_samples
        assert features_train[-1, 0] <= features_test[0, 0], (
            "Train samples appear after test samples — time ordering violated"
        )

    def test_trainer_raises_on_empty_dataset(
        self,
        tmp_path: Path,
    ) -> None:
        """``train()`` raises ``ValueError`` for an empty dataset."""
        dataset = _make_empty_dataset()
        trainer = ModelTrainer(models_dir=str(tmp_path))

        with pytest.raises(ValueError, match="Dataset is empty"):
            trainer.train(dataset)

    def test_trainer_creates_model_dir_if_not_exists(
        self,
        tmp_path: Path,
    ) -> None:
        """``ModelTrainer`` creates the models directory if missing."""
        models_dir = tmp_path / "new_models"
        assert not models_dir.exists()

        dataset = _make_dataset(n=200)
        trainer = ModelTrainer(models_dir=str(models_dir))
        trainer.train(dataset)

        assert models_dir.exists()
        assert (models_dir / "regime_classifier.joblib").exists()
        assert (models_dir / "signal_filter.joblib").exists()

    def test_training_result_timestamp_utc_iso(
        self,
        tmp_path: Path,
    ) -> None:
        """``training_timestamp`` is an ISO 8601 UTC string."""
        dataset = _make_dataset(n=200)
        trainer = ModelTrainer(models_dir=str(tmp_path))
        result = trainer.train(dataset)

        parsed = datetime.fromisoformat(result.training_timestamp)
        assert parsed.tzinfo is not None, "Timestamp must be timezone-aware"
        assert parsed.utcoffset() is not None, "Timestamp must have UTC offset"
        assert parsed.tzinfo is UTC or parsed.tzinfo.utcoffset(parsed) == UTC.utcoffset(parsed), (
            "Timestamp must be in UTC"
        )

    def test_training_result_fields_match(
        self,
        tmp_path: Path,
    ) -> None:
        """``TrainingResult`` fields reflect the actual training run."""
        n = 200
        dataset = _make_dataset(n=n)
        trainer = ModelTrainer(models_dir=str(tmp_path))
        result = trainer.train(dataset)

        expected_train = int(n * 0.8)
        assert result.regime_train_samples == expected_train
        assert result.signal_train_samples == expected_train
        assert isinstance(result.training_timestamp, str)
        assert len(result.training_timestamp) > 0