from __future__ import annotations

"""Training dataset builder for offline model training.

Never called during LIVE or PAPER trading — training is offline only.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import MLError
from ml.features.loader import MLDatasetLoader


@dataclass(frozen=True)
class TrainingDataset:
    """Holds feature matrix and label vector for model training."""

    X: np.ndarray
    y: np.ndarray
    symbol: str
    timeframe: str
    n_samples: int
    n_features: int
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class TrainingDatasetBuilder:
    """Async builder that loads and concatenates data from multiple symbols/timeframes."""

    def __init__(self, loader: MLDatasetLoader | None = None, config: N1V2Config | None = None) -> None:
        self._loader = loader or MLDatasetLoader()
        self._config = config

    async def load_all(
        self,
        symbols: list[str],
        timeframes: list[str],
        data_root: Path,
    ) -> TrainingDataset:
        """Load and concatenate all symbol/timeframe combinations.

        Args:
            symbols: Trading symbols (e.g. ``["BTC/USDT", "ETH/USDT"]``).
            timeframes: Timeframes (e.g. ``["1h", "4h"]``).
            data_root: Root directory of historical parquet files.

        Returns:
            A ``TrainingDataset`` with shuffled rows (``random_state=42``).

        Raises:
            MLError: If total samples < 100 after label filtering.
        """
        all_X: list[np.ndarray] = []
        all_y: list[np.ndarray] = []

        for symbol in symbols:
            for tf in timeframes:
                X, y = await self._loader.load(symbol, tf, data_root)
                if X.shape[0] > 0:
                    all_X.append(X)
                    all_y.append(y)

        if not all_X:
            raise MLError(
                "TrainingDatasetBuilder: no data loaded from any symbol/timeframe combination",
                retryable=False,
            )

        X_concat = np.concatenate(all_X, axis=0)
        y_concat = np.concatenate(all_y, axis=0)

        # Shuffle with fixed seed
        rng = np.random.default_rng(42)
        indices = np.arange(X_concat.shape[0])
        rng.shuffle(indices)
        X_shuffled = X_concat[indices]
        y_shuffled = y_concat[indices]

        n_samples = X_shuffled.shape[0]
        if n_samples < 100:
            raise MLError(
                f"TrainingDatasetBuilder: only {n_samples} samples after filtering, minimum 100 required",
                retryable=False,
            )

        symbol_str = ",".join(symbols)
        tf_str = ",".join(timeframes)

        return TrainingDataset(
            X=X_shuffled,
            y=y_shuffled,
            symbol=symbol_str,
            timeframe=tf_str,
            n_samples=n_samples,
            n_features=X_shuffled.shape[1],
        )