from __future__ import annotations

"""Dataset loader that reads parquet files and produces feature/label arrays."""

import asyncio
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from infrastructure.exceptions import MLError
from infrastructure.types import OHLCV
from ml.features.engineer import FeatureEngineer


class MLDatasetLoader:
    """Loads parquet files from ``historical_data/`` and produces ``(X, y)`` arrays for training.

    Labels are derived by applying SMA/ATR-based regime detection logic inline
    (no import from ``strategy/``).  Rows labelled ``UNKNOWN`` (4) are dropped.
    """

    # Threshold constants matching RuleBasedRegimeDetector
    _SMA_SHORT = 20
    _SMA_LONG = 50
    _ATR_PERIOD = 14
    _TRENDING_THRESHOLD = 0.02  # 2% price vs SMA

    def __init__(self, engineer: FeatureEngineer | None = None) -> None:
        self._engineer = engineer or FeatureEngineer()

    async def load(self, symbol: str, timeframe: str, data_root: Path) -> tuple[np.ndarray, np.ndarray]:
        """Load and featurise a parquet file.

        Args:
            symbol: Trading symbol (e.g. ``"BTC/USDT"``).
            timeframe: Timeframe string (e.g. ``"1h"``).
            data_root: Root directory for historical data.

        Returns:
            ``(X, y)`` where ``X`` has shape ``(n_bars, 21)`` and ``y`` has
            shape ``(n_bars,)`` with labels ``{0: RANGING, 1: TRENDING_UP,
            2: TRENDING_DOWN, 3: VOLATILE}`` (UNKNOWN dropped).

        Raises:
            MLError: With ``retryable=False`` if file not found, ``True`` on I/O error.
        """
        # Sanitise symbol for filesystem path
        safe_symbol = symbol.replace("/", "_")
        file_path = data_root / f"{safe_symbol}_{timeframe}.parquet"

        if not file_path.exists():
            raise MLError(
                f"Dataset file not found: {file_path}",
                retryable=False,
            )

        try:
            df: pd.DataFrame = await asyncio.to_thread(pd.read_parquet, file_path)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError, FileNotFoundError) as exc:
            # I/O errors (OSError excluding FileNotFoundError) are retryable; others are not.
            retryable = isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError)
            raise MLError(
                f"Failed to read parquet file {file_path}: {exc}",
                retryable=retryable,
            ) from exc

        if df.empty:
            return np.empty((0, 21), dtype=np.float32), np.empty((0,), dtype=np.int32)

        # Convert DataFrame rows to OHLCV list
        bars = []
        for _, row in df.iterrows():
            bars.append(OHLCV(
                symbol=symbol,
                timeframe=None,  # type: ignore[arg-type]  # timeline is loaded externally
                timestamp=row.get("timestamp", pd.Timestamp.now("UTC")).to_pydatetime(),
                open=Decimal(str(row["open"])),
                high=Decimal(str(row["high"])),
                low=Decimal(str(row["low"])),
                close=Decimal(str(row["close"])),
                volume=Decimal(str(row["volume"])),
            ))

        # Compute features
        X = self._engineer.compute(bars)

        # Derive labels (no import from strategy/)
        y = self._label_bars(bars)

        # Drop UNKNOWN (4)
        mask = y != 4
        X = X[mask]
        y = y[mask]

        return X.astype(np.float32), y.astype(np.int32)

    def _label_bars(self, bars: list[OHLCV]) -> np.ndarray:  # noqa: C901
        """Derive regime labels from OHLCV bars using SMA/ATR thresholds.

        Labels:
            0 = RANGING, 1 = TRENDING_UP, 2 = TRENDING_DOWN, 3 = VOLATILE, 4 = UNKNOWN
        """
        n = len(bars)
        close = np.array([float(b.close) for b in bars])
        high = np.array([float(b.high) for b in bars])
        low = np.array([float(b.low) for b in bars])

        labels = np.full(n, 4, dtype=np.int32)

        # SMA short/long
        sma_short = np.zeros(n)
        sma_long = np.zeros(n)
        for i in range(self._SMA_SHORT - 1, n):
            sma_short[i] = np.mean(close[i - self._SMA_SHORT + 1 : i + 1])
        for i in range(self._SMA_LONG - 1, n):
            sma_long[i] = np.mean(close[i - self._SMA_LONG + 1 : i + 1])

        # ATR for volatility detection
        atr = np.zeros(n)
        tr = np.maximum(
            high - low,
            np.maximum(
                np.abs(high - np.roll(close, 1)),
                np.abs(low - np.roll(close, 1)),
            ),
        )
        tr[0] = high[0] - low[0]
        alpha = 2.0 / (self._ATR_PERIOD + 1)
        atr[0] = tr[0]
        for i in range(1, n):
            atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]

        for i in range(self._SMA_LONG, n):
            # Volatile if ATR/close > 5%
            if atr[i] / close[i] > 0.05:
                labels[i] = 3
                continue

            price_vs_sma = (close[i] - sma_long[i]) / sma_long[i]
            if price_vs_sma > self._TRENDING_THRESHOLD:
                labels[i] = 1
            elif price_vs_sma < -self._TRENDING_THRESHOLD:
                labels[i] = 2
            else:
                labels[i] = 0

        return labels