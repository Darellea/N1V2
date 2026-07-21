from __future__ import annotations

"""Regime classifier wrapping a scikit-learn RandomForestClassifier."""

import asyncio
import warnings
from pathlib import Path

import joblib
import numpy as np
import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel
from infrastructure.exceptions import MLError
from infrastructure.types import OHLCV
from ml.features.engineer import FeatureEngineer
from ml.interfaces import RegimeDetectorProtocol

logger = structlog.get_logger(__name__)


def _predict_safe(model: object, X: np.ndarray) -> np.ndarray:
    """Run ``model.predict(X)`` with sklearn parallel UserWarning suppressed.

    ``RandomForestClassifier`` with ``n_jobs=-1`` uses sklearn's internal
    ``Parallel``/``delayed`` which can fire ``UserWarning`` from
    ``sklearn.utils.parallel._FuncWrapper.__call__`` when config or warning
    filters are not propagated to worker threads.  This is harmless and comes
    from sklearn internals — the scoped suppression below is the minimal fix.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            module="sklearn.utils.parallel",
        )
        return model.predict(X)  # type: ignore[union-attr]


class RegimeClassifier(RegimeDetectorProtocol):
    """Wraps a ``RandomForestClassifier`` for regime detection.

    Cold start: if no model is loaded, ``detect()`` returns
    ``RegimeLabel.UNKNOWN`` and logs a warning.
    """

    def __init__(self, engineer: FeatureEngineer, config: N1V2Config) -> None:
        self._engineer = engineer
        self._config = config
        self._model: object | None = None
        self._model_version: str = "unloaded"

    @property
    def model_version(self) -> str:
        """Return the loaded model version or ``"unloaded"``."""
        return self._model_version

    async def load_model(self, path: Path) -> None:
        """Load a joblib model artifact.

        The artifact must be a dict with keys ``"model"`` and
        ``"model_version"``, or a raw estimator (version set to ISO timestamp).
        """
        try:
            artifact: object = await asyncio.to_thread(joblib.load, path)
        except (OSError, FileNotFoundError, ValueError, RuntimeError) as exc:
            raise MLError(
                f"Failed to load regime model from {path}: {exc}",
                retryable=False,
            ) from exc

        if isinstance(artifact, dict):
            self._model = artifact.get("model")
            self._model_version = str(artifact.get("model_version", "unknown"))
        else:
            self._model = artifact
            self._model_version = "unknown"

        logger.info("regime_model_loaded", path=str(path), version=self._model_version)

    async def detect(self, bars: list[OHLCV]) -> RegimeLabel:
        """Classify the current market regime.

        Cold start: returns ``RegimeLabel.UNKNOWN`` if no model loaded.
        """
        if self._model is None:
            logger.warning("regime_classifier_cold_start", message="No model loaded, returning UNKNOWN")
            return RegimeLabel.UNKNOWN

        features = self._engineer.compute(bars)
        if features.shape[0] == 0:
            return RegimeLabel.UNKNOWN

        # Take last bar's feature vector
        last_features = features[-1, :].reshape(1, -1)

        try:
            pred: np.ndarray = await asyncio.to_thread(_predict_safe, self._model, last_features)
        except (ValueError, AttributeError) as exc:
            raise MLError(
                f"Regime classifier inference failed: {exc}",
                retryable=False,
            ) from exc

        label_int = int(pred[0])
        label_map = {
            0: RegimeLabel.RANGING,
            1: RegimeLabel.TRENDING_UP,
            2: RegimeLabel.TRENDING_DOWN,
            3: RegimeLabel.VOLATILE,
        }
        return label_map.get(label_int, RegimeLabel.UNKNOWN)