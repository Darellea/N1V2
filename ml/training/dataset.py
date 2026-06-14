from __future__ import annotations

"""Training dataset construction for ML model training.

This module provides the ``TrainingDataset`` frozen dataclass and
``DatasetBuilder`` class for loading historical parquet data, computing
features, and deriving regime/signal labels.

Training is offline only — never imported during LIVE or PAPER trading.
"""

import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import structlog

from ml.features.engineer import FeatureEngineer
from infrastructure.config.models import N1V2Config

logger = structlog.get_logger(__name__)

_REQUIRED_COLUMNS: set[str] = {
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "symbol",
    "timeframe",
}

_WARMUP_DROP_ROWS: int = 50
_FORWARD_BARS: int = 5  # deprecated: use config.ml.label_forward_bars
_SIGNAL_RETURN_THRESHOLD: float = 0.008  # deprecated: use config.ml.label_return_threshold
_MIN_USABLE_ROWS: int = 100
_FEATURE_COUNT: int = 21
_TRAIN_TEST_SPLIT: float = 0.2


@dataclass(frozen=True)
class TrainingDataset:
    """Frozen container for a complete training dataset.

    Per-symbol 80/20 train/test splits are computed during build so that
    temporal leakage across symbols is avoided.  The full merged arrays
    are retained in ``features`` / ``regime_labels`` / ``signal_labels``
    for backward compatibility (e.g. ``train_models.py`` evaluation).  The
    ``ModelTrainer`` uses ``features_train`` / ``features_test`` etc.
    """

    features: np.ndarray  # shape (N, 21), float32 — full merged dataset
    regime_labels: np.ndarray  # shape (N,), int — full merged dataset
    signal_labels: np.ndarray  # shape (N,), int — full merged dataset
    feature_names: list[str]  # length 21
    sample_count: int  # N
    symbol_count: int
    timeframe: str
    features_train: np.ndarray  # shape (N_train, 21), float32
    features_test: np.ndarray  # shape (N_test, 21), float32
    regime_labels_train: np.ndarray  # shape (N_train,), int
    regime_labels_test: np.ndarray  # shape (N_test,), int
    signal_labels_train: np.ndarray  # shape (N_train,), int
    signal_labels_test: np.ndarray  # shape (N_test,), int

    def __post_init__(self) -> None:
        if self.features.shape[1] != _FEATURE_COUNT:
            raise ValueError(
                f"features.shape[1] must be {_FEATURE_COUNT}, "
                f"got {self.features.shape[1]}",
            )
        if not (self.features.shape[0] == len(self.regime_labels) == len(self.signal_labels)):
            raise ValueError(
                f"Mismatched array lengths: features={self.features.shape[0]}, "
                f"regime_labels={len(self.regime_labels)}, "
                f"signal_labels={len(self.signal_labels)}",
            )
        if self.features_train.shape[1] != _FEATURE_COUNT:
            raise ValueError(
                f"features_train.shape[1] must be {_FEATURE_COUNT}, "
                f"got {self.features_train.shape[1]}",
            )
        if self.features_test.shape[1] != _FEATURE_COUNT:
            raise ValueError(
                f"features_test.shape[1] must be {_FEATURE_COUNT}, "
                f"got {self.features_test.shape[1]}",
            )
        # Validate sample_count matches features shape
        object.__setattr__(self, "sample_count", self.features.shape[0])


class DatasetBuilder:
    """Builds a ``TrainingDataset`` from parquet files in ``historical_data/``.

    Synchronous only — training is offline, never part of the live async loop.
    """

    def __init__(self, data_dir: str = "historical_data", config: N1V2Config | None = None) -> None:
        self._data_dir = Path(data_dir)
        self._config = config
        self._engineer = FeatureEngineer()

    def build(
        self,
        timeframe: str = "1h",
    ) -> TrainingDataset:
        """Load all matching parquet files, compute features, and derive labels.

        Each symbol is split independently into train (first 80 %) and test
        (last 20 %) before concatenation to prevent temporal leakage across
        symbols.

        Args:
            timeframe: Timeframe string to filter files (e.g. ``"1h"``, ``"4h"``).

        Returns:
            A ``TrainingDataset`` with features and labels for all symbols merged.

        Raises:
            FileNotFoundError: If no parquet files are found for the timeframe.
        """
        dfs = self._load_parquet_files(timeframe)
        if not dfs:
            raise FileNotFoundError(
                f"No parquet files found for timeframe '{timeframe}' "
                f"under {self._data_dir}",
            )

        all_features: list[np.ndarray] = []
        all_regime_labels: list[np.ndarray] = []
        all_signal_labels: list[np.ndarray] = []
        all_features_train: list[np.ndarray] = []
        all_features_test: list[np.ndarray] = []
        all_regime_train: list[np.ndarray] = []
        all_regime_test: list[np.ndarray] = []
        all_signal_train: list[np.ndarray] = []
        all_signal_test: list[np.ndarray] = []
        symbols_seen: set[str] = set()

        for df in dfs:
            symbol = df["symbol"].iloc[0]
            close_arr = df["close"].to_numpy(dtype=np.float64)
            bar_count_before = len(df)

            # Build OHLCV list for feature computation
            bars = []
            for _, row in df.iterrows():
                from decimal import Decimal  # noqa: needed for OHLCV construction

                bars.append(
                    _make_ohlcv_from_row(row, symbol),
                )

            # Compute features (sync — training is offline)
            features = self._engineer.compute(bars)  # (N, 21)

            # Drop warmup rows (indicator stabilisation period)
            features = features[_WARMUP_DROP_ROWS:]
            close_arr = close_arr[_WARMUP_DROP_ROWS:]
            df = df.iloc[_WARMUP_DROP_ROWS:]
            bars = bars[_WARMUP_DROP_ROWS:]

            # Drop rows where ALL features are 0.0 and close is non-zero
            # (these are sentinel rows from insufficient indicator history)
            feature_sum = np.sum(np.abs(features), axis=1)  # (N,)
            sentinel_mask = (feature_sum == 0.0) & (close_arr != 0.0)
            keep_mask = ~sentinel_mask
            features = features[keep_mask]
            close_arr = close_arr[keep_mask]
            bars = [b for b, keep in zip(bars, keep_mask) if keep]

            if len(features) < _MIN_USABLE_ROWS:
                logger.warning(
                    "dataset_symbol_insufficient_data",
                    symbol=symbol,
                    rows_available=len(features),
                    min_required=_MIN_USABLE_ROWS,
                )
                continue

            # Compute close array for label functions
            close_arr_full = np.array([float(b.close) for b in bars], dtype=np.float64)

            # Regime labels
            regime_labels = self._label_regime(features, close_arr_full)

            # Signal labels (drops last 5 rows internally)
            volume_arr_full = np.array([float(b.volume) for b in bars], dtype=np.float64)
            signal_labels, usable_len = self._label_signal(close_arr_full, volume_arr_full)

            logger.info(
                "signal_label_distribution",
                symbol=symbol,
                positive_count=int(np.sum(signal_labels == 1)),
                negative_count=int(np.sum(signal_labels == 0)),
                positive_rate=float(np.mean(signal_labels)),
                total_samples=len(signal_labels),
            )

            # Trim features and regime_labels to match signal_labels length
            features = features[:usable_len]
            regime_labels = regime_labels[:usable_len]

            if len(features) < _MIN_USABLE_ROWS:
                logger.warning(
                    "dataset_symbol_insufficient_data_after_labelling",
                    symbol=symbol,
                    rows_available=len(features),
                    min_required=_MIN_USABLE_ROWS,
                )
                continue

            # Per-symbol split: first 80 % train, last 20 % test (temporal order preserved)
            split_idx = int(len(features) * (1.0 - _TRAIN_TEST_SPLIT))
            features_train = features[:split_idx]
            features_test = features[split_idx:]
            regime_train = regime_labels[:split_idx]
            regime_test = regime_labels[split_idx:]
            signal_train = signal_labels[:split_idx]
            signal_test = signal_labels[split_idx:]

            all_features.append(features)
            all_regime_labels.append(regime_labels)
            all_signal_labels.append(signal_labels)
            all_features_train.append(features_train)
            all_features_test.append(features_test)
            all_regime_train.append(regime_train)
            all_regime_test.append(regime_test)
            all_signal_train.append(signal_train)
            all_signal_test.append(signal_test)
            symbols_seen.add(symbol)

            logger.info(
                "dataset_symbol_processed",
                symbol=symbol,
                rows=len(features),
                train_rows=len(features_train),
                test_rows=len(features_test),
                bar_count_before=bar_count_before,
            )

        if not all_features:
            raise FileNotFoundError(
                f"No usable data found for timeframe '{timeframe}' "
                f"under {self._data_dir}",
            )

        merged_features = np.vstack(all_features)
        merged_regime = np.concatenate(all_regime_labels)
        merged_signal = np.concatenate(all_signal_labels)
        merged_features_train = np.vstack(all_features_train)
        merged_features_test = np.vstack(all_features_test)
        merged_regime_train = np.concatenate(all_regime_train)
        merged_regime_test = np.concatenate(all_regime_test)
        merged_signal_train = np.concatenate(all_signal_train)
        merged_signal_test = np.concatenate(all_signal_test)

        return TrainingDataset(
            features=merged_features.astype(np.float32),
            regime_labels=merged_regime.astype(np.int32),
            signal_labels=merged_signal.astype(np.int32),
            feature_names=list(self._engineer.feature_names),
            sample_count=merged_features.shape[0],
            symbol_count=len(symbols_seen),
            timeframe=timeframe,
            features_train=merged_features_train.astype(np.float32),
            features_test=merged_features_test.astype(np.float32),
            regime_labels_train=merged_regime_train.astype(np.int32),
            regime_labels_test=merged_regime_test.astype(np.int32),
            signal_labels_train=merged_signal_train.astype(np.int32),
            signal_labels_test=merged_signal_test.astype(np.int32),
        )

    def _load_parquet_files(self, timeframe: str) -> list[pd.DataFrame]:
        """Discover and load all parquet files matching *timeframe*.

        Glob pattern: all ``.parquet`` files under *data_dir*.  Files are
        filtered to those whose stem (filename without extension) matches
        the requested *timeframe*.

        Returns:
            A list of DataFrames, each with validated columns.
        """
        pattern = str(self._data_dir / "**/*.parquet")
        matching_files: list[Path] = []

        for path_str in glob.glob(pattern, recursive=True):
            path = Path(path_str)
            if path.stem == timeframe:
                matching_files.append(path)

        if not matching_files:
            logger.warning(
                "dataset_no_parquet_files_found",
                timeframe=timeframe,
                pattern=pattern,
            )
            return []

        loaded: list[pd.DataFrame] = []
        for fpath in matching_files:
            try:
                df: pd.DataFrame = pd.read_parquet(fpath)
            except Exception:
                logger.warning(
                    "dataset_file_skipped",
                    path=str(fpath),
                )
                continue

            # Validate required columns
            missing = _REQUIRED_COLUMNS - set(df.columns)
            if missing:
                logger.warning(
                    "dataset_file_skipped",
                    path=str(fpath),
                    reason=f"missing columns: {missing}",
                )
                continue

            if df.empty:
                logger.warning(
                    "dataset_file_skipped",
                    path=str(fpath),
                    reason="empty dataframe",
                )
                continue

            # Ensure symbol column is standardised
            if df["symbol"].dtype == object:
                df["symbol"] = df["symbol"].astype(str)

            # Normalise timestamps to UTC
            if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            elif df["timestamp"].dt.tz is None:
                df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
            else:
                df["timestamp"] = df["timestamp"].dt.tz_convert("UTC")

            # Filter rows matching the requested timeframe
            df = df[df["timeframe"] == timeframe].copy()

            if df.empty:
                logger.warning(
                    "dataset_file_skipped",
                    path=str(fpath),
                    reason="no rows match timeframe",
                )
                continue

            # Sort by timestamp ascending
            df = df.sort_values("timestamp")
            df = df.reset_index(drop=True)

            loaded.append(df)

        return loaded

    def _label_regime(
        self,
        features: np.ndarray,
        close: np.ndarray,
    ) -> np.ndarray:
        """Derive regime labels from the 21-column feature matrix.

        Labels use ADX (column 15) and realized_volatility (column 20).

        Priority order:
            1. ADX_14 > 25 AND 20-bar close pct change > 0  → TRENDING_UP (1)
            2. ADX_14 > 25 AND 20-bar close pct change < 0  → TRENDING_DOWN (2)
            3. realized_volatility > 0.03                    → VOLATILE (3)
            Default                                           → RANGING (0)
        """
        n = len(features)
        labels = np.zeros(n, dtype=np.int32)

        adx = features[:, 15]  # ADX_14
        realized_vol = features[:, 20]  # realized_volatility

        # 20-bar close percentage change
        close_pct_change = np.zeros(n, dtype=np.float64)
        close_pct_change[20:] = (close[20:] - close[:-20]) / close[:-20]

        adx_threshold = self._config.ml.regime_adx_threshold if self._config else 25.0
        vol_threshold = self._config.ml.regime_volatility_threshold if self._config else 0.03

        # Priority 1 & 2: TRENDING (ADX > threshold)
        adx_mask = adx > adx_threshold
        up_mask = adx_mask & (close_pct_change > 0)
        down_mask = adx_mask & (close_pct_change < 0)
        labels[up_mask] = 1
        labels[down_mask] = 2

        # Priority 3: VOLATILE — only where not already TRENDING
        volatile_mask = (realized_vol > vol_threshold) & (labels == 0)
        labels[volatile_mask] = 3

        # Default is already 0 (RANGING)

        return labels

    def _label_signal(
        self,
        close: np.ndarray,
        volume: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:
        """Derive signal quality labels from forward return analysis.

        Two conditions are required for a positive label (logical AND):

            1. Strong forward return: ``(close[i+5] - close[i]) / close[i] > 0.008``
            2. Directional consistency: intermediate bars must not reverse > 50% of the move
               (``close[i+2] > close[i]) == (close[i+5] > close[i]``) AND
               (``close[i+3] > close[i]) == (close[i+5] > close[i]``)

        Volume confirmation (condition 3) has been removed — see C-1.1.

        The last 5 rows are dropped (no forward return available).

        Returns:
            ``(labels, usable_length)`` where *labels* has
            ``usable_length = len(close) - 5`` elements.
        """
        n = len(close)
        forward_bars = self._config.ml.label_forward_bars if self._config else _FORWARD_BARS
        return_threshold = self._config.ml.label_return_threshold if self._config else _SIGNAL_RETURN_THRESHOLD

        usable_len = n - forward_bars

        if usable_len <= 0:
            return np.empty((0,), dtype=np.int32), 0

        # Condition 1: strong forward return (> 0.8%)
        forward_return = (close[forward_bars:] - close[:usable_len]) / close[:usable_len]
        strong_return = forward_return > return_threshold

        # Condition 2: directional consistency
        # close[i+2] and close[i+3] must be in same direction as close[i+forward_bars]
        close_i = close[:usable_len]
        close_i2 = close[2:2 + usable_len]
        close_i3 = close[3:3 + usable_len]
        close_i5 = close[forward_bars:forward_bars + usable_len]

        direction_i2 = close_i2 > close_i
        direction_i3 = close_i3 > close_i
        direction_i5 = close_i5 > close_i

        intermediate_consistent = (direction_i2 == direction_i5) & (direction_i3 == direction_i5)

        # Condition 3: volume confirmation (COMMENTED OUT per C-1.1)
        # Previously the positive label was AND-gated with volume[i] > 20-bar
        # trailing rolling mean volume.  This caused the model to become a volume
        # spike detector (76.9% feature importance on volume_ratio).  Re-enable
        # by uncommenting the block below and adding `& volume_confirmed` to
        # the np.where condition.
        #
        # if volume is not None and len(volume) >= n:
        #     volume_float = volume.astype(np.float64)
        #     cumsum = np.zeros(len(volume) + 1, dtype=np.float64)
        #     np.cumsum(volume_float, out=cumsum[1:])
        #     rolling_mean = np.full(len(volume), np.nan, dtype=np.float64)
        #     rolling_mean[19:] = (cumsum[20:] - cumsum[:-20]) / 20.0
        #     volume_confirmed = volume[:usable_len] > rolling_mean[:usable_len]
        # else:
        #     volume_confirmed = np.ones(usable_len, dtype=bool)

        labels = np.where(
            strong_return & intermediate_consistent,
            1,
            0,
        ).astype(np.int32)

        return labels, usable_len


def _make_ohlcv_from_row(row: pd.Series, symbol: str) -> "OHLCV":  # noqa: ANN401
    """Construct an OHLCV named tuple from a DataFrame row."""
    from decimal import Decimal

    from infrastructure.enums import Timeframe
    from infrastructure.types import OHLCV

    return OHLCV(
        symbol=symbol,
        timeframe=Timeframe(row["timeframe"]),
        timestamp=row["timestamp"].to_pydatetime(),
        open=Decimal(str(row["open"])),
        high=Decimal(str(row["high"])),
        low=Decimal(str(row["low"])),
        close=Decimal(str(row["close"])),
        volume=Decimal(str(row["volume"])),
    )