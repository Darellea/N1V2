# risk/

**Layer 3 — stateless risk evaluation, position sizing, and stop calculation.**

## Allowed imports
- `infrastructure/` (layer 0)
- `data/` (layer 1)

## Forbidden imports
- `execution/` and all `Order`-related types from execution layer
- Concrete `strategy/` classes (only `TradingSignal` from infrastructure is allowed)

## Files

| File | Purpose |
|------|---------|
| `interfaces.py` | `RiskManagerInterface` ABC (three-method split) |
| `manager.py` | Default implementation wiring all risk checks together |
| `sizer.py` | Position sizing methods: `fixed_percent`, `atr`, `volatility`, `kelly` |
| `stops.py` | Stop-loss and take-profit calculators; returns `StopLevels` |
| `circuit_breaker.py` | `CircuitBreaker` wrapper for all external I/O calls |
| `adaptive.py` | Performance-feedback multipliers; adjusts risk based on recent P&L |
| `exceptions.py` | `RiskRejectedError`, `InsufficientMarginError`, `CircuitOpenError` |

## Statelessness rule

`RiskManagerInterface` implementations must have **no mutable instance state**.
All per-call context is passed via `PortfolioState`. This enables horizontal scaling
and parallel signal evaluation without locking.

## Three-method API

```python
decision  = risk.evaluate(signal, portfolio, market_data)
size      = risk.size_position(signal, portfolio, market_data)
stops     = risk.compute_stops(signal, market_data)
```

`evaluate()` must be called first. `size_position()` and `compute_stops()` are
only called when `decision.approved == True`.
