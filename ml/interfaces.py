from __future__ import annotations

import numpy as np
from typing import Any, Protocol, runtime_checkable
from pathlib import Path

from infrastructure.enums import RegimeLabel
from infrastructure.signals import TradingSignal
from infrastructure.types import OHLCV


@runtime_checkable
class RegimeDetectorProtocol(Protocol):
    """Protocol for regime detection models."""

    async def detect(self, bars: list[OHLCV]) -> RegimeLabel:
        """Classify the current market regime from OHLCV bars."""
        ...


@runtime_checkable
class SignalFilterProtocol(Protocol):
    """Protocol for signal confidence scoring models."""

    async def filter(self, signal: TradingSignal) -> float:
        """Return a confidence score in [0.0, 1.0] for the given signal."""
        ...


@runtime_checkable
class ModelLoaderProtocol(Protocol):
    """Protocol for serializing/deserializing model artifacts."""

    async def load(self, path: Path) -> Any:  # noqa: ANN401 — model type is framework-agnostic
        """Load a model artifact from disk."""
        ...

    async def save(self, model: Any, path: Path) -> None:  # noqa: ANN401 — model type is framework-agnostic
        """Persist a model artifact to disk."""
        ...


@runtime_checkable
class FeatureEngineerProtocol(Protocol):
    """Protocol for computing feature vectors from OHLCV bars."""

    def compute(self, bars: list[OHLCV]) -> np.ndarray:
        """Return a float32 feature matrix of shape ``(len(bars), n_features)``."""
        ...