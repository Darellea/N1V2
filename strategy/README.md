# strategy/

**Layer 2 — signal generation, regime detection, and ensemble aggregation.**

## Allowed imports
- `infrastructure/` (layer 0)
- `data/` (layer 1)

## Forbidden imports
- `risk/`, `execution/`

## Files

| File | Purpose |
|------|---------|
| `base.py` | `BaseStrategy` ABC; defines the full strategy contract |
| `regime/detector.py` | `MarketRegimeDetector` interface and rule-based implementation |
| `regime/selector.py` | `StrategySelector`; maps detected regime → strategy class |
| `signals/aggregator.py` | Ensemble aggregation: weighted voting, confidence merging |
| `signals/validator.py` | Signal deduplication, timestamp validation, conflict detection |
| `impls/` | Concrete strategy implementations (EMA cross, RSI, MACD, etc.) |

## Extending

Implement `BaseStrategy` and add to `impls/`. Register in `config.json` under
`strategies.active_strategies`. No manual factory registration needed.

## Signal contract

Every `TradingSignal` returned by `generate_signals()` must:
1. Set `bar_timestamp = ctx.bar_timestamp` (never `datetime.now()`).
2. Compute `idempotency_key = sha256(strategy_id + symbol + signal_type + bar_timestamp)`.
3. Have `amount > 0` for all ENTRY signals.
