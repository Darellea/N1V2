from __future__ import annotations

"""Tests for ``ml/training/dataset.py``."""

import hashlib
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from structlog.testing import capture_logs

from ml.features.engineer import FeatureEngineer
from ml.training.dataset import DatasetBuilder, TrainingDataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ohlcv_df(
    n: int = 200,
    start_price: float = 50000.0,
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    include_exchange: bool = True,
    trend_up: bool = True,
    volatile: bool = False,
) -> pd.DataFrame:
    """Generate a deterministic OHLCV DataFrame with realistic feature data.

    Creates a price series that can produce meaningful ADX / volatility values
    so that FeatureEngineer returns non-zero features.
    """
    rng = np.random.RandomState(42)
    base_ts = datetime(2024, 1, 1, tzinfo=timezone.utc)

    records = []
    close = start_price
    for i in range(n):
        ts = base_ts.replace(hour=0, minute=0).replace(hour=i % 24)
        if i > 0 and i % 24 == 0:
            ts = base_ts.replace(hour=0, minute=0).replace(
                day=base_ts.day + i // 24,
                hour=i % 24,
            )

        if trend_up:
            close += float(rng.uniform(10, 100))
        else:
            close += float(rng.uniform(-100, 100))

        if volatile:
            change = float(rng.uniform(-500, 500))
            close += change

        if close < 1000:
            close = 1000

        high = close * float(rng.uniform(1.001, 1.02))
        low = close * float(rng.uniform(0.98, 0.999))
        vol = float(rng.uniform(90, 110))

        row = {
            "timestamp": ts,
            "open": close - 5,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "symbol": symbol,
            "timeframe": timeframe,
        }
        if include_exchange:
            row["exchange"] = "binance"
        records.append(row)

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def _write_parquet(df: pd.DataFrame, path: Path) -> Path:
    """Write a DataFrame to a parquet file, creating parent dirs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


# ---------------------------------------------------------------------------
# TrainingDataset tests
# ---------------------------------------------------------------------------


class TestTrainingDataset:
    @staticmethod
    def _dummy_split(
        n: int = 10,
    ) -> dict[str, np.ndarray]:
        """Build dummy per-split fields for a dataset of *n* rows."""
        split_idx = int(n * 0.8)
        feats = np.zeros((n, 21), dtype=np.float32)
        return {
            "features_train": feats[:split_idx],
            "features_test": feats[split_idx:],
            "regime_labels_train": np.zeros(split_idx, dtype=np.int32),
            "regime_labels_test": np.zeros(n - split_idx, dtype=np.int32),
            "signal_labels_train": np.zeros(split_idx, dtype=np.int32),
            "signal_labels_test": np.zeros(n - split_idx, dtype=np.int32),
        }

    def test_training_dataset_frozen(self) -> None:
        """Verify TrainingDataset is frozen and cannot be mutated."""
        split = self._dummy_split(10)
        ds = TrainingDataset(
            features=np.zeros((10, 21), dtype=np.float32),
            regime_labels=np.zeros(10, dtype=np.int32),
            signal_labels=np.zeros(10, dtype=np.int32),
            feature_names=["f1"] * 21,
            sample_count=10,
            symbol_count=1,
            timeframe="1h",
            **split,
        )
        with pytest.raises((AttributeError, TypeError, ValueError)):
            ds.features = np.zeros((5, 21), dtype=np.float32)  # type: ignore[misc]

    def test_training_dataset_shape_validation_mismatched_lengths(self) -> None:
        """Mismatched array lengths should raise ValueError."""
        split = self._dummy_split(10)
        with pytest.raises(ValueError, match="Mismatched array lengths"):
            TrainingDataset(
                features=np.zeros((10, 21), dtype=np.float32),
                regime_labels=np.zeros(9, dtype=np.int32),  # wrong length
                signal_labels=np.zeros(10, dtype=np.int32),
                feature_names=["f1"] * 21,
                sample_count=10,
                symbol_count=1,
                timeframe="1h",
                **split,
            )

    def test_training_dataset_shape_validation_wrong_feature_count(self) -> None:
        """Wrong feature dimension should raise ValueError."""
        with pytest.raises(ValueError, match="features.shape.*1.*must be 21"):
            TrainingDataset(
                features=np.zeros((10, 20), dtype=np.float32),  # wrong dim
                regime_labels=np.zeros(10, dtype=np.int32),
                signal_labels=np.zeros(10, dtype=np.int32),
                feature_names=["f1"] * 20,
                sample_count=10,
                symbol_count=1,
                timeframe="1h",
                features_train=np.zeros((8, 21), dtype=np.float32),
                features_test=np.zeros((2, 21), dtype=np.float32),
                regime_labels_train=np.zeros(8, dtype=np.int32),
                regime_labels_test=np.zeros(2, dtype=np.int32),
                signal_labels_train=np.zeros(8, dtype=np.int32),
                signal_labels_test=np.zeros(2, dtype=np.int32),
            )

    def test_sample_count_matches_features(self) -> None:
        """sample_count should be overridden to match features.shape[0]."""
        split = self._dummy_split(42)
        ds = TrainingDataset(
            features=np.zeros((42, 21), dtype=np.float32),
            regime_labels=np.zeros(42, dtype=np.int32),
            signal_labels=np.zeros(42, dtype=np.int32),
            feature_names=["f1"] * 21,
            sample_count=0,  # intentionally wrong — should be overwritten
            symbol_count=1,
            timeframe="1h",
            **split,
        )
        assert ds.sample_count == 42


# ---------------------------------------------------------------------------
# DatasetBuilder tests
# ---------------------------------------------------------------------------


class TestDatasetBuilder:
    def test_dataset_builder_loads_parquet_files(self, tmp_path: Path) -> None:
        """Verify DatasetBuilder loads parquet files and produces a dataset."""
        df = _make_ohlcv_df(n=200, symbol="BTC/USDT")
        _write_parquet(df, tmp_path / "binance" / "BTCUSDT" / "1h.parquet")

        builder = DatasetBuilder(data_dir=str(tmp_path))
        dataset = builder.build(timeframe="1h")

        assert isinstance(dataset, TrainingDataset)
        assert dataset.sample_count > 0
        assert dataset.features.shape[1] == 21
        assert dataset.symbol_count == 1
        assert dataset.timeframe == "1h"

    def test_dataset_builder_drops_warmup_rows(self, tmp_path: Path) -> None:
        """Verify first 50 rows per symbol are dropped (warmup)."""
        n_rows = 200
        df = _make_ohlcv_df(n=n_rows, symbol="BTC/USDT")
        _write_parquet(df, tmp_path / "binance" / "BTCUSDT" / "1h.parquet")

        builder = DatasetBuilder(data_dir=str(tmp_path))
        dataset = builder.build(timeframe="1h")

        # After warmup drop (50) + sentinel drop + signal drop (5), we expect
        # fewer rows than n_rows - 50 (since some sentinel rows may be dropped)
        assert dataset.sample_count <= n_rows - 50 - 5
        assert dataset.sample_count > 0

    def test_dataset_builder_skips_missing_columns(self, tmp_path: Path) -> None:
        """Parquet files missing required columns should be skipped with warning."""
        df = _make_ohlcv_df(n=100, symbol="BTC/USDT")
        df = df.drop(columns=["open"])  # missing required column
        _write_parquet(df, tmp_path / "binance" / "BTCUSDT" / "1h.parquet")

        builder = DatasetBuilder(data_dir=str(tmp_path))
        with pytest.raises(FileNotFoundError, match="No parquet files found"):
            builder.build(timeframe="1h")

    def test_empty_parquet_directory_raises(self, tmp_path: Path) -> None:
        """An empty data directory should raise FileNotFoundError."""
        builder = DatasetBuilder(data_dir=str(tmp_path))
        with pytest.raises(FileNotFoundError, match="No parquet files found"):
            builder.build(timeframe="1h")

    def test_multiple_symbols_merged(self, tmp_path: Path) -> None:
        """Verify that multiple symbol parquet files are merged."""
        df1 = _make_ohlcv_df(n=200, symbol="BTC/USDT")
        df2 = _make_ohlcv_df(n=200, symbol="ETH/USDT")
        _write_parquet(df1, tmp_path / "binance" / "BTCUSDT" / "1h.parquet")
        _write_parquet(df2, tmp_path / "binance" / "ETHUSDT" / "1h.parquet")

        builder = DatasetBuilder(data_dir=str(tmp_path))
        dataset = builder.build(timeframe="1h")
        assert dataset.symbol_count == 2

    def test_dataset_builder_drops_last_5_rows(self, tmp_path: Path) -> None:
        """The last 5 rows per symbol should be dropped (signal label forward look)."""
        df = _make_ohlcv_df(n=200, symbol="BTC/USDT")
        _write_parquet(df, tmp_path / "binance" / "BTCUSDT" / "1h.parquet")

        builder = DatasetBuilder(data_dir=str(tmp_path))
        # Monkey-patch to track close array length
        original_label_signal = builder._label_signal

        def tracking_label_signal(close, volume=None):
            result, usable_len = original_label_signal(close, volume)
            # Verify usable_len = len(close) - 5
            assert usable_len == len(close) - 5
            return result, usable_len

        builder._label_signal = tracking_label_signal
        dataset = builder.build(timeframe="1h")
        assert dataset.sample_count > 0


# ---------------------------------------------------------------------------
# Regime label tests
# ---------------------------------------------------------------------------


class TestRegimeLabelling:
    """Unit tests for _label_regime with synthetic feature data."""

    @pytest.fixture
    def builder(self) -> DatasetBuilder:
        return DatasetBuilder(data_dir="/tmp/nonexistent")

    def _make_features(
        self,
        adx_values: list[float],
        vol_values: list[float],
        close_values: list[float],
    ) -> np.ndarray:
        """Build a feature matrix with custom ADX (col 15) and realized_vol (col 20)."""
        n = len(adx_values)
        features = np.zeros((n, 21), dtype=np.float32)
        features[:, 15] = adx_values
        features[:, 20] = vol_values
        # Set a few other columns to non-zero so they look valid
        features[:, 0] = close_values  # SMA_20 placeholder
        return features

    def test_regime_label_trending_up(self, builder: DatasetBuilder) -> None:
        """ADX > 25 and positive 20-bar return → label 1."""
        n = 50
        close = np.linspace(50000, 55000, n)  # trending up
        adx = np.full(n, 30.0)  # high ADX
        vol = np.full(n, 0.01)  # low vol
        features = self._make_features(adx, vol, close)
        # Patch close_pct_change by simulating 20 bars of history
        # Row 20+ should have positive close_pct_change

        labels = builder._label_regime(features, close)

        # Row 0-19 have 0 for close_pct_change (no history), so they should be RANGING (0)
        assert labels[0] == 0, f"Row 0 expected RANGING, got {labels[0]}"
        # Rows 20+ should be TRENDING_UP (1) because ADX > 25 and close_pct_change > 0
        assert labels[20] == 1, f"Row 20 expected TRENDING_UP, got {labels[20]}"
        # Most later rows should be TRENDING_UP
        assert np.all(labels[20:] == 1), f"Expected all 1s after row 20, got {labels[20:]}"

    def test_regime_label_trending_down(self, builder: DatasetBuilder) -> None:
        """ADX > 25 and negative 20-bar return → label 2."""
        n = 50
        close = np.linspace(55000, 50000, n)  # trending down
        adx = np.full(n, 40.0)
        vol = np.full(n, 0.01)
        features = self._make_features(adx, vol, close)

        labels = builder._label_regime(features, close)

        assert labels[0] == 0
        # Rows 20+ should be TRENDING_DOWN (2)
        # The first few rows 20+ might have close_pct_change ~0 or negative
        assert labels[20] == 2, f"Row 20 expected TRENDING_DOWN, got {labels[20]}"
        assert np.all(labels[20:] == 2)

    def test_regime_label_volatile(self, builder: DatasetBuilder) -> None:
        """Low ADX but high realized_volatility → label 3."""
        n = 50
        close = np.linspace(50000, 50100, n)  # mostly flat
        adx = np.full(n, 10.0)  # low ADX
        vol = np.full(n, 0.05)  # high vol
        features = self._make_features(adx, vol, close)

        labels = builder._label_regime(features, close)

        # Rows 20+ should be VOLATILE (3) because ADX <= 25 and realized_vol > 0.03
        for i in range(20, n):
            assert labels[i] == 3, f"Row {i} expected VOLATILE, got {labels[i]}"

    def test_regime_label_ranging_default(self, builder: DatasetBuilder) -> None:
        """Low ADX and low volatility → label 0."""
        n = 50
        close = np.linspace(50000, 50100, n)  # mostly flat
        adx = np.full(n, 15.0)  # low ADX
        vol = np.full(n, 0.01)  # low vol
        features = self._make_features(adx, vol, close)

        labels = builder._label_regime(features, close)

        # Recent rows that have close_pct_change near 0 should be RANGING (0)
        for i in range(0, n):
            assert labels[i] == 0, f"Row {i} expected RANGING, got {labels[i]}"

    def test_regime_label_trending_wins_over_volatile(self, builder: DatasetBuilder) -> None:
        """When both ADX > 25 and realized_vol > 0.03, TRENDING wins."""
        n = 50
        close = np.linspace(50000, 60000, n)  # strong uptrend
        adx = np.full(n, 35.0)  # high ADX
        vol = np.full(n, 0.05)  # high vol (would be VOLATILE if ADX wasn't high)
        features = self._make_features(adx, vol, close)

        labels = builder._label_regime(features, close)

        # Row 20+ should be TRENDING_UP (1), not VOLATILE (3)
        assert labels[20] == 1, f"Row 20 expected TRENDING_UP, got {labels[20]}"
        assert np.all(labels[20:] == 1)


# ---------------------------------------------------------------------------
# Signal label tests
# ---------------------------------------------------------------------------


class TestSignalLabelling:
    """Unit tests for _label_signal."""

    @pytest.fixture
    def builder(self) -> DatasetBuilder:
        return DatasetBuilder(data_dir="/tmp/nonexistent")

    def test_signal_label_positive(self, builder: DatasetBuilder) -> None:
        """All 3 conditions met: strong return, directional consistency, volume confirmation → label 1."""
        n = 30
        # Start at 100, go up significantly (step 2 = 2% per bar)
        close = np.array([100.0 + i * 2 for i in range(n)], dtype=np.float64)
        # For i=19, forward return = (close[24] - close[19]) / close[19]
        # = (148 - 138) / 138 ≈ 0.072 > 0.008 ✓
        # Condition 2: close[21]=142 > 138, close[22]=144 > 138, close[24]=148 > 138 → consistent ✓
        # Condition 3: volume[19] > rolling_mean_20[19]. Set volume low for first 20 bars,
        # high at bar 19 so it exceeds the trailing mean
        volume = np.zeros(n, dtype=np.float64)
        volume[:19] = 50.0  # low volume for first 19 bars
        volume[19] = 200.0  # spike at bar 19 → above rolling mean of 50.0

        labels, usable_len = builder._label_signal(close, volume)

        assert usable_len == n - 5
        assert len(labels) == usable_len
        # Position i=19 maps directly to label index 19 (close[:25] has same indices)
        # All 3 conditions should be met
        assert labels[19] == 1, f"Expected label 1 at close index 19, got {labels[19]}"

    def test_signal_label_negative(self, builder: DatasetBuilder) -> None:
        """Flat close: forward_return = 0.0 < 0.008 → label 0."""
        n = 25
        close = np.full(n, 100.0, dtype=np.float64)
        # forward_return = 0.0 < 0.008 → label 0 regardless of volume

        volume = np.full(n, 100.0, dtype=np.float64)
        labels, usable_len = builder._label_signal(close, volume)

        assert usable_len == n - 5
        assert len(labels) == usable_len
        assert np.all(labels == 0), f"Expected all 0s, got {labels}"

    def test_signal_label_edge_case(self, builder: DatasetBuilder) -> None:
        """Forward return below tightened 0.008 threshold should be label 0."""
        close = np.array([100.0, 100.5, 101.0, 101.5, 102.0, 100.6], dtype=np.float64)
        # n=6, usable_len=1
        # forward_return = (100.6 - 100.0) / 100.0 = 0.006 < 0.008 → label 0
        # (also fails condition 2: close_i5=100.6 > 100 but close_i2=101.0 > 100,
        #  close_i3=101.5 > 100 — direction IS consistent, but condition 1 fails)

        volume = np.full(6, 100.0, dtype=np.float64)
        labels, usable_len = builder._label_signal(close, volume)

        assert usable_len == 1
        assert labels[0] == 0

    def test_signal_too_few_bars(self, builder: DatasetBuilder) -> None:
        """Fewer than 6 bars should return empty labels."""
        close = np.array([100.0, 101.0, 102.0, 103.0], dtype=np.float64)
        labels, usable_len = builder._label_signal(close)
        assert usable_len == 0
        assert len(labels) == 0


# ---------------------------------------------------------------------------
# Integration tests (end-to-end with real FeatureEngineer)
# ---------------------------------------------------------------------------


class TestDatasetBuilderIntegration:
    def test_end_to_end_with_real_parquet(self, tmp_path: Path) -> None:
        """Full pipeline: parquet → features → labels → TrainingDataset."""
        n = 300
        df = _make_ohlcv_df(n=n, symbol="BTC/USDT")
        _write_parquet(df, tmp_path / "binance" / "BTCUSDT" / "1h.parquet")

        builder = DatasetBuilder(data_dir=str(tmp_path))
        dataset = builder.build(timeframe="1h")

        assert dataset.features.shape[0] == dataset.sample_count
        assert dataset.features.shape[1] == 21
        assert dataset.regime_labels.shape[0] == dataset.sample_count
        assert dataset.signal_labels.shape[0] == dataset.sample_count
        assert set(np.unique(dataset.regime_labels)).issubset({0, 1, 2, 3})
        assert set(np.unique(dataset.signal_labels)).issubset({0, 1})

    def test_skips_insufficient_data_symbol(self, tmp_path: Path) -> None:
        """A symbol with too few usable rows should be skipped."""
        # 70 bars: 50 warmup drop + 20 remaining, but < 100 min usable rows.
        # Must be >= 50 for FeatureEngineer's SMA_50 to not crash.
        n = 70
        df = _make_ohlcv_df(n=n, symbol="BTC/USDT")
        _write_parquet(df, tmp_path / "binance" / "BTCUSDT" / "1h.parquet")

        builder = DatasetBuilder(data_dir=str(tmp_path))
        with pytest.raises(FileNotFoundError, match="No usable data"):
            builder.build(timeframe="1h")
