# ml/

**Peer layer — sits alongside the 4-layer stack, not inside any layer.**

The `ml` module owns feature engineering, model training, inference, regime classification, signal filtering, and model lifecycle monitoring. It feeds into `strategy/` and `risk/` but must remain decoupled from them.

## Allowed Imports

- `infrastructure/`
- `data/`

## Forbidden Imports

- `strategy/`, `risk/`, `execution/`

## Architecture

```
OHLCV bars → FeatureEngineer.compute()
  → 21-column feature matrix (SMA, EMA, MACD, RSI, BB, ATR, Stoch, ADX, OBV, VWAP, etc.)
  → feature_hash (SHA-256)
  → PredictionCache check → hit: return cached MLPrediction
  → miss:
      → RegimeClassifier.detect() → RegimeLabel
      → SignalFilterModel.filter() → confidence [0.0, 1.0]
      → MLPrediction(direction, confidence, regime, model_version, feature_hash)
      → PredictionCache.put()
```

## Key Files

| File | Purpose |
|------|---------|
| `interfaces.py` | `RegimeDetectorProtocol`, `SignalFilterProtocol`, `ModelLoaderProtocol`, `FeatureEngineerProtocol` |
| `features/engineer.py` | `FeatureEngineer` — 21 technical indicator features per bar (numpy float32 matrix) |
| `models/regime.py` | `RegimeClassifier` — market regime detection (trending_up/down, ranging, volatile, unknown) |
| `models/signal_filter.py` | `SignalFilterModel` — signal quality prediction (RandomForest) |
| `serving/predictor.py` | `MLPredictor` — central inference entry point with caching, timeouts, semaphore |
| `serving/cache.py` | `PredictionCache` — TTL-based cache keyed by `feature_hash` |
| `trainer.py` | Training orchestration and experiment tracking |
| `model_loader.py` | Load persisted models from disk |
| `model_monitor.py` | Performance and latency monitoring |
| `pipeline.py` | End-to-end ML pipeline composition |

## Feature Engineering

`FeatureEngineer` computes 21 features per bar, zero-indexed:
```
SMA_20, SMA_50, EMA_12, EMA_26, MACD_line, MACD_signal,
RSI_14, BB_upper, BB_middle, BB_lower, BB_bandwidth, BB_pct_B,
ATR_14, Stoch_K, Stoch_D, ADX_14, OBV, VWAP,
volume_ratio, log_return, realized_volatility
```

Features use only data up to and including the current bar (no lookahead). Bars with insufficient history are filled with 0.0.

Cache key includes a **symbol component** (Fix 1) to prevent cross-symbol feature pollution when the engineer is called with bars from different symbols.

## Label Generation

Labels are generated with **volume confirmation** (improved ROC-AUC from 0.583 to 0.886):
- A THRESHOLD direction label must be confirmed by above-median volume ratio
- Reduces noise from price movements on thin liquidity

## Model Training

- **Algorithm**: RandomForest for signal quality prediction
- **Training**: `scripts/train_models.py` — trains `regime_classifier.joblib` and `signal_filter.joblib`
- **Cold start**: Missing model files at startup produce `RegimeLabel.UNKNOWN` (regime) and 0.0 confidence — the system continues running without ML filtering
- Training code never runs during LIVE or PAPER trading

## Inference

- **Timeout**: `max_inference_ms=2000` (Fix 26 — raised from 500ms to prevent timeout failures on large bar windows)
- **Semaphore**: 4 concurrent inference slots (`asyncio.Semaphore(4)`)
- **Cache**: TTL-based, keyed by feature_hash (SHA-256 of feature vector)
- **Fallback**: On timeout or cache miss, returns `MLPrediction(direction=0, confidence=0.0, regime=UNKNOWN)`

## MLPrediction Flow into TradingSignal

```python
MLPrediction(
    direction=1 | -1 | 0,    # -1: SHORT, 0: HOLD, 1: LONG
    confidence=0.0..1.0,      # signal quality score
    regime=RegimeLabel,       # trending_up/down, ranging, volatile, unknown
    model_version=str,        # model artifact version
    feature_hash=str,         # SHA-256 of feature vector for cache dedup
)
```

`MLPredictor.predict()` direction always matches the signal type (the signal filter is a quality classifier, not directional). The `MLPrediction` is merged into `TradingSignal.metadata` and consumed by `MLConfidenceFilter` and `SignalCombiner`.

## Non-Determinism Fix

`asyncio.to_thread()` scheduling variance (previously caused flaky test failures) was resolved by fixing the feature cache key to include the symbol component.

## Configuration

| Key | Default | Description |
|-----|---------|-------------|
| `ml.use_regime_scaling` | true | Apply regime-based size multiplier |
| `ml.max_inference_ms` | 2000 | Inference timeout per bar |
| `ml.prediction_cache_ttl_seconds` | 3600 | Feature cache TTL |
| `ml.prediction_cache_max_size` | 1000 | Max cache entries |

## Known Issues

- Models trained on `models_volume_confirmed/` dataset — retrain if data schema changes
- Feature hash collisions possible with 256-bit SHA-256 but not addressed
- Cold-start (no model files) silently falls back to UNKNOWN regime and 0.0 confidence — no warning escalation
