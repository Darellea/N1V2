# execution/

**Layer 4 — order lifecycle, idempotency, exchange adapters, and fill reconciliation.**

## Allowed Imports

- `infrastructure/` (layer 0)
- `data/` (layer 1)
- `risk/` shared contracts only via `infrastructure/`

## Forbidden Imports

- `strategy/` (any concrete strategy class or `BaseStrategy`)
- `risk/manager.py` (the concrete implementation)

## Key Files

| File | Purpose |
|------|---------|
| `interfaces.py` | `BaseExecutor` ABC with `mode` + `submit_order` |
| `order_manager.py` | Order lifecycle: create → submit → track → close |
| `idempotency.py` | Mandatory idempotency registry; prevents duplicate submissions |
| `partial_fill.py` | Background reconciliation loop for partially filled orders |
| `executors/backtest.py` | Deterministic bar-by-bar fill simulation |
| `executors/paper.py` | Paper trading: real data, simulated fills |
| `executors/live.py` | Live exchange execution via exchange adapter |
| `executors/twap.py` | Time-weighted average price execution |
| `executors/vwap.py` | Volume-weighted average price execution |
| `executors/dca.py` | Dollar-cost averaging execution |
| `exchange/client.py` | `BaseExchangeClient` adapter interface |
| `exchange/binance.py` | Binance-specific adapter |
| `exchange/ccxt_generic.py` | CCXT generic adapter (all other exchanges) |

## Idempotency

`idempotency_key` from `TradingSignal` is mandatory. The registry rejects any `submit_order()` call whose key already exists. Keys expire after configurable TTL.

## Mode Assertion

At startup, `BotEngine` asserts: `executor.mode == config.trading_mode`. Mismatch raises `ConfigurationError` and halts startup.

## Signal Replacement

When `signal_replacement_enabled` is true, an open position may be replaced by a new signal if:
- New signal's `blended_confidence` exceeds current position's confidence by at least `signal_replacement_min_confidence_delta`
- Position has been held for at least `signal_replacement_min_holding_bars`

**Known issue**: Fee/slippage asymmetry on replacement not accounted for in backtest.
