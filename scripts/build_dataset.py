#!/usr/bin/env python3
"""
Dataset Builder for N1V2 Backtesting

Fetches historical OHLCV data via CCXT async, normalizes it, and saves as
Parquet files with an explicit UTC-aware schema for deterministic backtesting.

Usage:
    python scripts/build_dataset.py --dry-run
    python scripts/build_dataset.py --symbols BTC/USDT ETH/USDT --timeframes 1h 4h
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import ccxt.async_support as ccxt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import structlog

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.BoundLogger,
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

log = structlog.get_logger()

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_EXCHANGE = "binance"
DEFAULT_SYMBOLS = ["ADA/USDT", "BNB/USDT", "BTC/USDT", "ETH/USDT", "SOL/USDT"]
DEFAULT_TIMEFRAMES = ["1h", "4h", "1d"]
DEFAULT_SINCE = "2020-01-01"
DEFAULT_OUTPUT_DIR = "historical_data"
BATCH_LIMIT = 1000
RATE_LIMIT_SLEEP = 0.2
RETRY_WAIT = 5.0

# ---------------------------------------------------------------------------
# PyArrow schema
# ---------------------------------------------------------------------------

PARQUET_SCHEMA = pa.schema([
    pa.field("timestamp", pa.timestamp("ns", tz="UTC")),
    pa.field("open",      pa.float64()),
    pa.field("high",      pa.float64()),
    pa.field("low",       pa.float64()),
    pa.field("close",     pa.float64()),
    pa.field("volume",    pa.float64()),
    pa.field("symbol",    pa.string()),
    pa.field("exchange",  pa.string()),
    pa.field("timeframe", pa.string()),
])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def strip_slash(symbol: str) -> str:
    """BTC/USDT -> BTCUSDT for directory naming."""
    return symbol.replace("/", "")


def output_path(output_dir: str, exchange: str, symbol: str, timeframe: str) -> Path:
    return Path(output_dir) / exchange / strip_slash(symbol) / f"{timeframe}.parquet"


def date_to_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def timeframe_to_ms(tf: str) -> int:
    units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    unit = tf[-1]
    value = int(tf[:-1])
    if unit not in units:
        raise ValueError(f"Unsupported timeframe unit in: {tf!r}")
    return value * units[unit]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_ohlcv_df(df: pd.DataFrame, symbol: str, timeframe: str) -> pd.DataFrame:
    before = len(df)
    mask = (
        (df["high"] >= df["low"]) &
        (df["high"] >= df["open"]) &
        (df["high"] >= df["close"]) &
        (df["low"]  <= df["open"]) &
        (df["low"]  <= df["close"])
    )
    df = df[mask].copy()
    dropped = before - len(df)
    if dropped:
        log.warning("dropped invalid candles", symbol=symbol, timeframe=timeframe, count=dropped)
    return df


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------

async def fetch_symbol_timeframe(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    since_ms: int,
    until_ms: int,
) -> pd.DataFrame:
    tf_ms = timeframe_to_ms(timeframe)
    all_candles: list = []
    current_since = since_ms

    log.info("fetching", symbol=symbol, timeframe=timeframe)

    while current_since < until_ms:
        candles = None
        for attempt in range(2):
            try:
                candles = await exchange.fetch_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    since=current_since,
                    limit=BATCH_LIMIT,
                )
                break
            except Exception as exc:
                log.error(
                    "fetch batch failed",
                    symbol=symbol,
                    timeframe=timeframe,
                    attempt=attempt + 1,
                    error=str(exc),
                )
                if attempt == 0:
                    await asyncio.sleep(RETRY_WAIT)

        if not candles:
            log.warning("no candles returned, stopping", symbol=symbol, timeframe=timeframe)
            break

        all_candles.extend(candles)

        last_ts = candles[-1][0]
        current_since = last_ts + tf_ms

        await asyncio.sleep(RATE_LIMIT_SLEEP)

        if len(all_candles) > 200_000:
            log.warning("candle limit reached, stopping", symbol=symbol, timeframe=timeframe)
            break

    if not all_candles:
        log.error("no data fetched", symbol=symbol, timeframe=timeframe)
        return pd.DataFrame()

    df = pd.DataFrame(all_candles, columns=["timestamp_ms", "open", "high", "low", "close", "volume"])

    # Filter to requested range
    df = df[(df["timestamp_ms"] >= since_ms) & (df["timestamp_ms"] < until_ms)].copy()

    # Deduplicate
    df = df.drop_duplicates(subset=["timestamp_ms"]).sort_values("timestamp_ms").reset_index(drop=True)

    # Convert timestamp to UTC datetime
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df = df.drop(columns=["timestamp_ms"])

    # Embed metadata columns
    df["symbol"] = symbol
    df["exchange"] = exchange.id
    df["timeframe"] = timeframe

    # Ensure float64
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype("float64")

    # Validate OHLCV integrity
    df = validate_ohlcv_df(df, symbol, timeframe)

    # Reorder columns to match schema
    df = df[["timestamp", "open", "high", "low", "close", "volume", "symbol", "exchange", "timeframe"]]

    log.info("fetch complete", symbol=symbol, timeframe=timeframe, candles=len(df))
    return df


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_parquet(df: pd.DataFrame, path: Path, symbol: str, timeframe: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        log.warning("overwriting existing file", path=str(path))

    table = pa.Table.from_pandas(df, schema=PARQUET_SCHEMA, preserve_index=False)
    pq.write_table(table, path, compression="snappy")

    log.info(
        "saved",
        path=str(path),
        symbol=symbol,
        timeframe=timeframe,
        rows=len(df),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def run(args: argparse.Namespace) -> None:
    combinations = [(s, t) for s in args.symbols for t in args.timeframes]
    total = len(combinations)

    log.info("dataset builder starting", total_combinations=total, dry_run=args.dry_run)

    if args.dry_run:
        for symbol, timeframe in combinations:
            path = output_path(args.output_dir, args.exchange, symbol, timeframe)
            log.info("dry-run", symbol=symbol, timeframe=timeframe, output=str(path))
        log.info("dry-run complete, exiting")
        return

    since_ms = date_to_ms(args.since)
    until_ms = date_to_ms(args.until)

    exchange_class = getattr(ccxt, args.exchange)
    exchange: ccxt.Exchange = exchange_class({
        "enableRateLimit": True,
        "timeout": 30_000,
    })

    start_time = time.monotonic()
    total_candles = 0

    try:
        for symbol, timeframe in combinations:
            df = await fetch_symbol_timeframe(
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                since_ms=since_ms,
                until_ms=until_ms,
            )

            if df.empty:
                log.warning("skipping empty result", symbol=symbol, timeframe=timeframe)
                continue

            path = output_path(args.output_dir, args.exchange, symbol, timeframe)
            save_parquet(df, path, symbol, timeframe)
            total_candles += len(df)

    finally:
        await exchange.close()

    elapsed = time.monotonic() - start_time
    log.info(
        "all done",
        elapsed_seconds=round(elapsed, 1),
        total_candles=total_candles,
        files_written=total,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="N1V2 Dataset Builder")
    parser.add_argument("--exchange",    default=DEFAULT_EXCHANGE)
    parser.add_argument("--symbols",     nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--timeframes",  nargs="+", default=DEFAULT_TIMEFRAMES)
    parser.add_argument("--since",       default=DEFAULT_SINCE)
    parser.add_argument("--until",       default=today_str())
    parser.add_argument("--output-dir",  default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dry-run",     action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(run(args))