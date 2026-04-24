# execution/

**Layer 4 — order lifecycle, idempotency, exchange adapters, and fill reconciliation.**

## Allowed imports
- `infrastructure/` (layer 0)
- `data/` (layer 1)
- `risk/` shared contracts only (`RiskDecision`, `StopLevels` from `infrastructure/`)

## Forbidden imports
- `strategy/` (any concrete strategy class or `BaseStrategy`)
- `risk/manager.py` (the concrete implementation; contracts from `infrastructure/` are fine)

## Files

| File | Purpose |
|------|---------|
| `interfaces.py` | `BaseExecutor` ABC |
| `order_manager.py` | Order lifecycle: create → submit → track → close |
| `idempotency.py` | Mandatory idempotency registry; prevents duplicate submissions |
| `partial_fill.py` | Background reconciliation loop for partially filled orders |
| `executors/live.py` | Live exchange execution via `exchange/` adapter |
| `executors/paper.py` | Paper trading: real data, simulated fills |
| `executors/backtest.py` | Deterministic bar-by-bar simulation |
| `executors/twap.py` | Time-weighted average price execution |
| `executors/vwap.py` | Volume-weighted average price execution |
| `executors/dca.py` | Dollar-cost averaging execution |
| `exchange/base.py` | Exchange adapter interface |
| `exchange/binance.py` | Binance-specific adapter |
| `exchange/ccxt_generic.py` | CCXT generic adapter (all other exchanges) |

## Idempotency

`idempotency_key` from `TradingSignal` is mandatory. The registry rejects any
`submit_order()` call whose key already exists. Keys expire after configurable TTL.

## Mode assertion

At startup, `BotEngine` asserts:
```python
assert executor.mode == config.trading_mode
```
Mismatched mode raises `ConfigurationError` and halts startup.
