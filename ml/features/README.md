# ml/features/

Feature engineering and storage.

| File | Contents |
|------|----------|
| `store.py` | `FeatureStore` — shared between data layer and ML, keyed by symbol + timeframe |
| `engineer.py` | Feature computation from `OHLCV` (indicators, statistics) |

## FeatureStore
Read by `ml/serving/predictor.py` for online inference.
Written by `data/` layer as bars arrive. Thread/async-safe access required.
