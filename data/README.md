# data/

**Layer 1 — market data acquisition, caching, and feature computation.**

## Allowed imports
- `infrastructure/` (layer 0)

## Forbidden imports
- `strategy/`, `risk/`, `execution/`

## Files

| File | Purpose |
|------|---------|
| `interfaces.py` | `IHistoricalDataProvider`, `ILiveDataProvider` protocols |
| `fetcher.py` | CCXT-backed implementation of both data provider interfaces |
| `historical.py` | File-based loader: `.parquet` (preferred) and `.csv`; pagination support |
| `feature_store.py` | Versioned, TTL-aware feature cache; typed `FeatureResult` objects |
| `timeframe.py` | Multi-timeframe alignment, resampling, and bar synchronization |
| `exceptions.py` | `DataUnavailableError`, `StaleDataError`, `RateLimitError` |

## Notes

- `historical.py` loads `.parquet` by default; falls back to `.csv` if no parquet exists.
- All returned `OHLCV` objects are frozen dataclasses with `Decimal` fields.
- `fetch_ohlcv()` and `fetch_latest()` both return lists sorted **ascending** by timestamp.
- `stream_ticks()` returns an `AsyncIterator`; backtest providers raise `NotImplementedError`.
