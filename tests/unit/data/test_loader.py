from __future__ import annotations

from datetime import datetime, timezone, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from data.loader import ParquetDataLoader
from infrastructure.enums import Timeframe
from infrastructure.exceptions import DataFetchError
from infrastructure.types import OHLCV


def _make_mock_df(
    symbol: str = "BTC/USDT",
    count: int = 10,
    base_ts: datetime | None = None,
    exchange: str = "binance",
    timeframe: str = "1h",
) -> pd.DataFrame:
    if base_ts is None:
        base_ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(count):
        rows.append({
            "timestamp": pd.Timestamp(base_ts + timedelta(hours=i)),
            "open": 50000.0 + i * 10,
            "high": 50100.0 + i * 10,
            "low": 49900.0 + i * 10,
            "close": 50050.0 + i * 10,
            "volume": 100.0 + i,
            "symbol": "BTCUSDT",
            "exchange": exchange,
            "timeframe": timeframe,
        })
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def _naive(dt: datetime) -> datetime:
    """Strip tzinfo so pd.Timestamp(dt, tz='UTC') works inside loader."""
    return dt.replace(tzinfo=None)


class TestParquetDataLoader:
    async def test_fetch_returns_ascending_ohlcv(self, mocker) -> None:
        loader = ParquetDataLoader(data_root=Path("/fake/root"), config=MagicMock())
        mocker.patch.object(Path, "is_dir", return_value=True)
        mocker.patch(
            "data.loader._find_parquet",
            new=lambda *a: Path("/fake/root/binance/BTCUSDT/1h.parquet"),
        )
        df = _make_mock_df(count=5)
        mocker.patch("pandas.read_parquet", return_value=df)

        bars = await loader.fetch(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            start=_naive(datetime(2024, 1, 1, tzinfo=timezone.utc)),
            end=_naive(datetime(2024, 1, 1, 23, 59, tzinfo=timezone.utc)),
        )
        assert len(bars) == 5
        for i in range(1, len(bars)):
            assert bars[i].timestamp > bars[i - 1].timestamp

    async def test_all_price_volume_fields_are_decimal(self, mocker) -> None:
        loader = ParquetDataLoader(data_root=Path("/fake/root"), config=MagicMock())
        mocker.patch.object(Path, "is_dir", return_value=True)
        mocker.patch(
            "data.loader._find_parquet",
            new=lambda *a: Path("/fake/root/binance/BTCUSDT/1h.parquet"),
        )
        df = _make_mock_df(count=3)
        mocker.patch("pandas.read_parquet", return_value=df)

        bars = await loader.fetch(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            start=_naive(datetime(2024, 1, 1, tzinfo=timezone.utc)),
            end=_naive(datetime(2024, 1, 1, 23, 59, tzinfo=timezone.utc)),
        )
        for bar in bars:
            assert isinstance(bar.open, Decimal)
            assert isinstance(bar.high, Decimal)
            assert isinstance(bar.low, Decimal)
            assert isinstance(bar.close, Decimal)
            assert isinstance(bar.volume, Decimal)

    async def test_all_timestamps_are_utc_aware(self, mocker) -> None:
        loader = ParquetDataLoader(data_root=Path("/fake/root"), config=MagicMock())
        mocker.patch.object(Path, "is_dir", return_value=True)
        mocker.patch(
            "data.loader._find_parquet",
            new=lambda *a: Path("/fake/root/binance/BTCUSDT/1h.parquet"),
        )
        df = _make_mock_df(count=3)
        mocker.patch("pandas.read_parquet", return_value=df)

        bars = await loader.fetch(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            start=_naive(datetime(2024, 1, 1, tzinfo=timezone.utc)),
            end=_naive(datetime(2024, 1, 1, 23, 59, tzinfo=timezone.utc)),
        )
        for bar in bars:
            assert bar.timestamp.tzinfo is not None

    async def test_missing_file_raises_data_fetch_error_non_retryable(self, mocker) -> None:
        loader = ParquetDataLoader(data_root=Path("/fake/root"), config=MagicMock())
        mocker.patch.object(Path, "is_dir", return_value=True)
        mocker.patch("data.loader._find_parquet", new=lambda *a: None)

        with pytest.raises(DataFetchError) as excinfo:
            await loader.fetch(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                start=_naive(datetime(2024, 1, 1, tzinfo=timezone.utc)),
                end=_naive(datetime(2024, 1, 1, 23, 59, tzinfo=timezone.utc)),
            )
        assert excinfo.value.retryable is False

    async def test_io_error_raises_data_fetch_error_retryable(self, mocker) -> None:
        loader = ParquetDataLoader(data_root=Path("/fake/root"), config=MagicMock())
        mocker.patch.object(Path, "is_dir", return_value=True)
        mocker.patch(
            "data.loader._find_parquet",
            new=lambda *a: Path("/fake/root/binance/BTCUSDT/1h.parquet"),
        )
        mocker.patch("pandas.read_parquet", side_effect=OSError("disk failure"))

        with pytest.raises(DataFetchError) as excinfo:
            await loader.fetch(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                start=_naive(datetime(2024, 1, 1, tzinfo=timezone.utc)),
                end=_naive(datetime(2024, 1, 1, 23, 59, tzinfo=timezone.utc)),
            )
        assert excinfo.value.retryable is True

    async def test_results_filtered_to_inclusive_range(self, mocker) -> None:
        loader = ParquetDataLoader(data_root=Path("/fake/root"), config=MagicMock())
        mocker.patch.object(Path, "is_dir", return_value=True)
        mocker.patch(
            "data.loader._find_parquet",
            new=lambda *a: Path("/fake/root/binance/BTCUSDT/1h.parquet"),
        )
        base = datetime(2024, 1, 1, tzinfo=timezone.utc)
        df = _make_mock_df(count=24, base_ts=base)
        mocker.patch("pandas.read_parquet", return_value=df)

        bars = await loader.fetch(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            start=_naive(datetime(2024, 1, 1, 5, tzinfo=timezone.utc)),
            end=_naive(datetime(2024, 1, 1, 10, tzinfo=timezone.utc)),
        )
        assert len(bars) == 6

    async def test_empty_result_after_filter_returns_empty_list(self, mocker) -> None:
        loader = ParquetDataLoader(data_root=Path("/fake/root"), config=MagicMock())
        mocker.patch.object(Path, "is_dir", return_value=True)
        mocker.patch(
            "data.loader._find_parquet",
            new=lambda *a: Path("/fake/root/binance/BTCUSDT/1h.parquet"),
        )
        df = _make_mock_df(count=5)
        mocker.patch("pandas.read_parquet", return_value=df)

        bars = await loader.fetch(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            start=_naive(datetime(2025, 1, 1, tzinfo=timezone.utc)),
            end=_naive(datetime(2025, 1, 2, tzinfo=timezone.utc)),
        )
        assert bars == []

    async def test_mock_dataframe_has_correct_schema(self, mocker) -> None:
        loader = ParquetDataLoader(data_root=Path("/fake/root"), config=MagicMock())
        mocker.patch.object(Path, "is_dir", return_value=True)
        mocker.patch(
            "data.loader._find_parquet",
            new=lambda *a: Path("/fake/root/binance/BTCUSDT/1h.parquet"),
        )
        df = _make_mock_df(count=1)
        mocker.patch("pandas.read_parquet", return_value=df)

        expected_cols = {
            "timestamp", "open", "high", "low", "close", "volume",
            "symbol", "exchange", "timeframe",
        }
        assert expected_cols.issubset(set(df.columns))

    async def test_malformed_timestamp_raises_data_fetch_error(self, mocker) -> None:
        loader = ParquetDataLoader(data_root=Path("/fake/root"), config=MagicMock())
        mocker.patch.object(Path, "is_dir", return_value=True)
        mocker.patch(
            "data.loader._find_parquet",
            new=lambda *a: Path("/fake/root/binance/BTCUSDT/1h.parquet"),
        )
        df = _make_mock_df(count=3)
        # Introduce None values that become NaT after pd.to_datetime
        df.loc[0, "timestamp"] = None
        df.loc[2, "timestamp"] = None
        mocker.patch("pandas.read_parquet", return_value=df)

        with pytest.raises(DataFetchError) as excinfo:
            await loader.fetch(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                start=_naive(datetime(2024, 1, 1, tzinfo=timezone.utc)),
                end=_naive(datetime(2024, 1, 1, 23, 59, tzinfo=timezone.utc)),
            )
        assert "malformed" in str(excinfo.value).lower() or "NaT" in str(excinfo.value)
        assert excinfo.value.retryable is False