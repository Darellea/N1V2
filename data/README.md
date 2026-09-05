# data/

**Layer 1 — market data acquisition, caching, and feature computation.**

## Allowed Imports

- `infrastructure/` (layer 0)

## Forbidden Imports

- `strategy/`, `risk/`, `execution/`

## Architecture

```
Historical: IHistoricalDataProvider.fetch(symbol, timeframe, start, end) → list[OHLCV]
  ├── ParquetDataLoader (preferred) — reads from historical_data/
  ├── CSV fallback — reads from historical_data/ if no parquet exists
  └── CCXT-backed fetcher — live exchange API (for warmup/refresh)

Live: EventBus(EVENT_NEW_BAR) — BarOrchestrator polls exchange, publishes bars
  └── LiveDataFeed — retained as no-op push() for backwards compat (registry removed)

Caching: OHLCVCache — TTL-based bar cache
FeatureStore: versioned, TTL-aware feature cache with typed FeatureResult objects
```

## Key Files

| File | Purpose |
|------|---------|
| `interfaces.py` | `IHistoricalDataProvider` protocol |
| `fetcher.py` | (empty — historical CCXT fetcher removed) |
| `historical.py` | Parquet-preferred file loader with CSV fallback and pagination |
| `loader.py` | `ParquetDataLoader` — optimized parquet reader via `pd.read_parquet` in `asyncio.to_thread` |
| `cache.py` | `OHLCVCache` — TTL-based in-memory bar cache |
| `feature_store.py` | Versioned, TTL-aware feature cache with typed `FeatureResult` objects |
| `feed.py` | `LiveDataFeed` — no-op push() (bars flow via EventBus) |
| `timeframe.py` | Multi-timeframe alignment, resampling, and bar synchronization |
| `exceptions.py` | `DataUnavailableError`, `StaleDataError`, `RateLimitError` |

## Data Sources

| Source | Format | Location |
|--------|--------|----------|
| Historical (primary) | Parquet | `historical_data/<symbol>_<timeframe>.parquet` |
| Historical (fallback) | CSV | `historical_data/<symbol>_<timeframe>.csv` |

## Supported Symbols & Date Range

| Symbol | Date Range |
|--------|------------|
| BTC/USDT | 2022-06-01 to 2024-06-01 |
| ETH/USDT | 2022-06-01 to 2024-06-01 |
| BNB/USDT | 2022-06-01 to 2024-06-01 |
| ADA/USDT | 2022-06-01 to 2024-06-01 |

All data covers a full 2-year window at 4h timeframe (primary).

## Data Contract

All returned `OHLCV` objects are frozen dataclasses:

```python
@dataclass(frozen=True)
class OHLCV:
    symbol: str
    timeframe: Timeframe
    timestamp: datetime    # UTC-aware
    open: Decimal          # > 0
    high: Decimal          # >= low, open, close
    low: Decimal           # <= open, close
    close: Decimal         # > 0
    volume: Decimal        # >= 0
```

- `fetch_ohlcv()` and `fetch_latest()` return lists sorted **ascending** by timestamp
- `stream_ticks()` returns an `AsyncIterator`; backtest providers raise `NotImplementedError`
- All timestamps are UTC-aware (validated in `__post_init__`)
- All price/volume fields are `Decimal` (no floats)

## Historical Data Loading

`ParquetDataLoader` uses `asyncio.to_thread(pd.read_parquet, ...)` for non-blocking I/O. The loader:
1. Reads the full parquet file for the requested symbol/timeframe
2. Filters to the `[start, end]` range (inclusive)
3. Validates timestamps are UTC-aware and ascending
4. Returns `list[OHLCV]`

## No logs/ Directory

The project does not have a `logs/` directory. Logging is handled via `structlog` to stdout/stderr with structured JSON output. Log level is configured via `config.observability.log_level`.

## Known Issues

- Full 2-year parquet data loading may be slow on first run (cached in OS page cache after first read)
- No real-time data validation beyond OHLCV field constraints
- CSV fallback path not tested in CI
