from __future__ import annotations

"""Signal filter wrapping a scikit-learn GradientBoostingClassifier."""

import asyncio
import warnings
from pathlib import Path

import joblib
import numpy as np
import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import MLError
from infrastructure.signals import TradingSignal
from ml.interfaces import SignalFilterProtocol

logger = structlog.get_logger(__name__)


def _predict_proba_safe(model: object, X: np.ndarray) -> np.ndarray:
    """Run ``model.predict_proba(X)`` with sklearn parallel UserWarning suppressed.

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
        return model.predict_proba(X)  # type: ignore[union-attr]


class SignalFilterModel(SignalFilterProtocol):
    """Wraps a ``GradientBoostingClassifier`` for signal confidence scoring.

    Cold start: if no model is loaded, ``filter()`` returns ``0.0`` and logs
    a warning.
    """

    def __init__(self, config: N1V2Config) -> None:
        self._config = config
        self._model: object | None = None
        self._model_version: str = "unloaded"

    @property
    def model_version(self) -> str:
        """Return the loaded model version or ``"unloaded"``."""
        return self._model_version

    async def load_model(self, path: Path) -> None:
        """Load a joblib model artifact."""
        try:
            artifact: object = await asyncio.to_thread(joblib.load, path)
        except (OSError, FileNotFoundError, ValueError, RuntimeError) as exc:
            raise MLError(
                f"Failed to load signal filter model from {path}: {exc}",
                retryable=False,
            ) from exc

        if isinstance(artifact, dict):
            self._model = artifact.get("model")
            self._model_version = str(artifact.get("model_version", "unknown"))
        else:
            self._model = artifact
            self._model_version = "unknown"

        logger.info("signal_filter_model_loaded", path=str(path), version=self._model_version)

    async def filter(self, signal: TradingSignal) -> float:
        """Score the signal confidence.

        Cold start: returns ``0.0``.

        Raises:
            MLError: If ``signal.metadata["features"]`` is missing or malformed.
        """
        if self._model is None:
            logger.warning("signal_filter_cold_start", message="No model loaded, returning 0.0")
            return 0.0

        raw_features = signal.metadata.get("features")
        if raw_features is None or not isinstance(raw_features, (list, np.ndarray)):
            raise MLError(
                "SignalFilterModel: signal.metadata['features'] is missing or not a list",
                retryable=False,
            )

        try:
            features = np.array(raw_features, dtype=np.float32).reshape(1, -1)
        except (ValueError, AttributeError) as exc:
            raise MLError(
                f"SignalFilterModel: malformed feature vector: {exc}",
                retryable=False,
            ) from exc

        try:
            proba: np.ndarray = await asyncio.to_thread(_predict_proba_safe, self._model, features)
        except (ValueError, IndexError) as exc:
            raise MLError(
                f"Signal filter inference failed: {exc}",
                retryable=False,
            ) from exc

        # Return confidence for the positive class (assumes binary, class 1)
        confidence = float(proba[0][-1]) if proba.shape[1] >= 2 else float(proba[0][0])
        return confidence