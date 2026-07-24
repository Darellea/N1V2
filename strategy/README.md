# strategy/

**Layer 2 — signal generation, regime detection, and ensemble aggregation.**

## Allowed Imports

- `infrastructure/` (layer 0)
- `data/` (layer 1)
- `ml/` (peer layer — ML predictions)

## Forbidden Imports

- `risk/`, `execution/`

## Architecture

```
SignalContext (bars, correlation_id)
  → BaseStrategy.generate_signals() → list[TradingSignal]
    → SignalCombiner.combine() (dedup by symbol+type, sort by confidence, cap)
      → MLConfidenceFilter.filter() (gate by ml_prediction confidence)
```

## 8 Strategy Implementations

All strategies live in `impls/` and extend `BaseStrategy`. Each generates LONG/SHORT/NEUTRAL signals with strategy-specific `technical_confidence`, which is blended with the ML prediction into `blended_confidence` for dedup and sizing.

| Strategy | File | Trigger | Technical Confidence |
|----------|------|---------|---------------------|
| **RSIStrategy** | `impls/rsi.py` | RSI crosses oversold (LONG) or overbought (SHORT) | RSI distance from threshold / ATR % of price |
| **EMACrossStrategy** | `impls/ema_cross.py` | EMA(12) crosses EMA(26) | Cross magnitude / ATR |
| **MACDStrategy** | `impls/macd.py` | MACD line crosses signal line | Histogram magnitude x4 / ATR |
| **BollingerStrategy** | `impls/bollinger.py` | Price touches lower (LONG) or upper (SHORT) band | Band deviation / ATR |
| **ATRBreakoutStrategy** | `impls/atr_breakout.py` | Price breaks out above/below ATR channel | Breakout distance / ATR |
| **DonchianStrategy** | `impls/donchian.py` | Close breaks above N-bar high or below N-bar low | Channel excess / ATR |
| **VWAPPullbackStrategy** | `impls/vwap_pullback.py` | Pullback toward VWAP after prior extension | Excess over threshold / ATR % of VWAP |
| **OBVStrategy** | `impls/obv.py` | OBV line crosses OBV-EMA | OBV-EMA spread / spread rolling std(20) |

All `technical_confidence` formulas were rewritten in Phase 2 to use volatility-adaptive denominators (ATR or rolling std) instead of price-relative thresholds, eliminating saturation at 1.0.

## Key Files

| File | Purpose |
|------|---------|
| `base.py` | `BaseStrategy` ABC: `validate_config()` + `generate_signals()` + guarded wrapper |
| `indicators.py` | Pure-function indicator implementations (ATR, RSI, EMA, MACD, Bollinger, etc.) |
| `regime/detector.py` | `MarketRegimeDetector` — rule-based regime classification |
| `regime/selector.py` | `StrategySelector` — maps detected regime to active strategies |
| `signals/combiner.py` | `SignalCombiner` — dedup by `(symbol, signal_type)`, keep highest `blended_confidence`, sort descending, cap at `max_signals_per_cycle` |
| `signals/filter.py` | `MLConfidenceFilter` — drops signals where ML direction=0, or ML confidence < threshold, or ML contradicts signal direction above threshold |
| `signals/validator.py` | Signal deduplication, timestamp validation, conflict detection |
| `context.py` | `SignalContextBuilder` — builds `SignalContext` from bars |
| `impls/` | 8 concrete strategy classes |

## Signal Contract

Every `TradingSignal` must:
1. Set `bar_timestamp = ctx.bar_timestamp` (never `datetime.now()`)
2. Compute `idempotency_key = sha256(strategy_id + symbol + signal_type + bar_timestamp)`
3. Have `amount > 0` for all ENTRY signals
4. Include `ml_prediction` in metadata (validated in `__post_init__`)

## ML Confidence Filtering

The `MLConfidenceFilter` applies two gates:
- **min_ml_confidence**: signals below this threshold are dropped. Currently `0.0` in production (no filtering). Compare with `risk.ml_contradiction_threshold` (0.40) — the relationship between these two thresholds remains unresolved.
- **Contradiction suppression**: if `ml_prediction.direction` contradicts the signal's direction and `ml_prediction.confidence > risk.ml_contradiction_threshold`, the signal is suppressed.

## Extending

1. Implement `BaseStrategy` in `impls/`
2. Register in `config/default.json` under `strategy.enabled_strategies`
3. Add config parameters in `infrastructure/config/defaults.py` and `config/models.py`

## Known Issues

- **SignalCombiner** confidence-normalization gap: ATRBreakout's raw confidence values may dominate Donchian in dedup, as blending uses raw strategy values without cross-strategy normalization
- **5 of 8 strategies** currently rank net-negative in solo backtests (pending re-verification after Fix 26)
- **DonchianStrategy** `min_ml_confidence` comparison (0.0 vs 0.40) unresolved — see AGENTS.md section 11
