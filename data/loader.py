from __future__ import annotations

import asyncio
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import List

import pandas as pd
import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe
from infrastructure.exceptions import DataFetchError
from infrastructure.types import OHLCV
from data.interfaces import IHistoricalDataProvider

logger = structlog.get_logger(__name__)

_SYMBOL_PATH_MAP: dict[str, str] = {
    "ADA/USDT": "ADAUSDT",
    "BNB/USDT": "BNBUSDT",
    "BTC/USDT": "BTCUSDT",
    "ETH/USDT": "ETHUSDT",
    "SOL/USDT": "SOLUSDT",
}

_PARQUET_SCHEMA_COLS: set[str] = {
    "timestamp", "open", "high", "low", "close", "volume",
    "symbol", "exchange", "timeframe",
}

_TIMEFRAME_DIR_MAP: dict[Timeframe, str] = {
    Timeframe.H1: "1h",
    Timeframe.H4: "4h",
    Timeframe.D1: "1d",
}


class ParquetDataLoader(IHistoricalDataProvider):
    """IHistoricalDataProvider implementation backed by Parquet files.

    Path pattern: ``{data_root}/{exchange}/{symbol_usdt}/{timeframe_str}.parquet``
    The ``exchange`` column inside the Parquet file is authoritative over the
    directory name.
    """

    def __init__(self, data_root: Path, config: N1V2Config) -> None:
        self._data_root = data_root
        self._config = config

    async def fetch(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> List[OHLCV]:
        symbol_dir = _SYMBOL_PATH_MAP.get(symbol)
        if symbol_dir is None:
            raise DataFetchError(
                f"Unsupported symbol: {symbol}",
                retryable=False,
            )

        tf_str = _TIMEFRAME_DIR_MAP.get(timeframe)
        if tf_str is None:
            raise DataFetchError(
                f"Unsupported timeframe: {timeframe}",
                retryable=False,
            )

        # Walk all exchange subdirectories to find the parquet file.
        # The exchange column inside the file is authoritative, but we
        # must search by directory layout first.
        if not self._data_root.is_dir():
            raise DataFetchError(
                f"Data root does not exist: {self._data_root}",
                retryable=False,
            )

        parquet_path = await asyncio.to_thread(
            _find_parquet,
            self._data_root,
            symbol_dir,
            tf_str,
        )
        if parquet_path is None:
            raise DataFetchError(
                f"Parquet file not found for {symbol} ({timeframe}) "
                f"under {self._data_root}",
                retryable=False,
            )

        try:
            df: pd.DataFrame = await asyncio.to_thread(
                pd.read_parquet, parquet_path,
            )
        except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError, FileNotFoundError) as exc:
            # I/O errors (OSError excluding FileNotFoundError) are retryable; others are not.
            retryable = isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError)
            raise DataFetchError(
                f"I/O error reading {parquet_path}: {exc}",
                retryable=retryable,
            ) from exc

        # Validate required columns exist.
        missing_cols = _PARQUET_SCHEMA_COLS - set(df.columns)
        if missing_cols:
            raise DataFetchError(
                f"Parquet file {parquet_path} is missing columns: {missing_cols}",
                retryable=False,
            )

        # Filter by the authoritative exchange column.
        # We read the exchange value from the file rather than relying on
        # the directory name.
        file_exchange = df["exchange"].iloc[0] if not df.empty else ""
        # Keep only rows matching the exchange for safety, but since all
        # rows in a single file should share the same exchange this is
        # effectively a no-op guard.
        df = df[df["exchange"] == file_exchange]

        # Normalise symbol column only if not already in slash format (e.g. "BTCUSDT" → "BTC/USDT")
        if not df.empty and "/" not in str(df["symbol"].iloc[0]):
            df["symbol"] = df["symbol"].str.replace("USDT", "/USDT", n=1)

        # Filter by symbol (the column is authoritative).
        df = df[df["symbol"] == symbol]

        # Validate and normalise timestamps.
        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        if df["timestamp"].isna().any():
            bad_rows = df.loc[df["timestamp"].isna(), :].index.tolist()
            raise DataFetchError(
                f"Parquet file {parquet_path} contains {len(bad_rows)} malformed "
                f"timestamp(s) at row(s) {bad_rows} — NaT after to_datetime",
                retryable=False,
            )

        if df["timestamp"].dt.tz is None:
            raise DataFetchError(
                f"Parquet file {parquet_path} contains naive timestamps",
                retryable=False,
            )

        # Convert to UTC if not already.
        df["timestamp"] = df["timestamp"].dt.tz_convert("UTC")

        # Filter to [start, end] range, inclusive on both ends.
        # Ensure start/end are UTC-aware pandas Timestamps
        start_ts = pd.Timestamp(start)
        start_ts = start_ts.tz_convert("UTC") if start_ts.tzinfo else start_ts.tz_localize("UTC")
        end_ts = pd.Timestamp(end)
        end_ts = end_ts.tz_convert("UTC") if end_ts.tzinfo else end_ts.tz_localize("UTC")
        mask = (df["timestamp"] >= start_ts) & (
            df["timestamp"] <= end_ts
        )
        df = df.loc[mask]

        # Sort ascending by timestamp.
        df = df.sort_values("timestamp")

        # Convert float64 price/volume columns to Decimal.
        bars: List[OHLCV] = []
        for _, row in df.iterrows():
            ts = row["timestamp"].to_pydatetime()
            bars.append(
                OHLCV(
                    symbol=row["symbol"],
                    timeframe=timeframe,
                    timestamp=ts,
                    open=Decimal(str(row["open"])),
                    high=Decimal(str(row["high"])),
                    low=Decimal(str(row["low"])),
                    close=Decimal(str(row["close"])),
                    volume=Decimal(str(row["volume"])),
                ),
            )

        logger.info(
            "historical_data_fetched",
            symbol=symbol,
            timeframe=tf_str,
            row_count=len(bars),
            path=str(parquet_path),
        )

        return bars


def resolve_parquet_path(
    data_root: Path,
    symbol: str,
    timeframe: Timeframe,
) -> Path | None:
    """Resolve the parquet file that ``ParquetDataLoader`` would load.

    Public wrapper around the private lookup so other components (e.g. the
    backtest data manifest) can hash/inspect the exact same file.
    """
    symbol_dir = _SYMBOL_PATH_MAP.get(symbol)
    tf_str = _TIMEFRAME_DIR_MAP.get(timeframe)
    if symbol_dir is None or tf_str is None:
        return None
    return _find_parquet(data_root, symbol_dir, tf_str)


def _find_parquet(
    data_root: Path,
    symbol_dir: str,
    timeframe_str: str,
) -> Path | None:
    """Search exchange subdirectories for the expected parquet file.

    The directory layout is ``{exchange}/{symbol_usdt}/{timeframe}.parquet``.
    We iterate over immediate child directories of *data_root* (each is an
    exchange) and return the first match.
    """
    parquet_name = f"{timeframe_str}.parquet"

    for exchange_dir in data_root.iterdir():
        if not exchange_dir.is_dir():
            continue
        candidate = exchange_dir / symbol_dir / parquet_name
        if candidate.is_file():
            return candidate

    return None