# infrastructure/

**Layer 0 — imported by every other module. Imports nothing internal.**

This package is the single source of truth for all shared types, contracts, and
cross-cutting concerns. No business logic lives here.

## Files

| File | Purpose |
|------|---------|
| `enums.py` | `Timeframe`, `TradingMode`, `SignalType`, `SignalStrength` |
| `types.py` | `OHLCV`, `AccountSnapshot`, `ExecutionReport` |
| `signals.py` | `TradingSignal` (frozen), `SignalContext`, `RiskDecision`, `StopLevels` |
| `config.py` | Pydantic v2 settings model; env-var overrides via `N1V2_*` prefix |
| `logging.py` | structlog setup; context var propagation (strategy_id, symbol, order_id) |
| `di.py` | Lightweight DI container; singleton and transient registrations |
| `cache.py` | `CacheInterface` + Redis and in-memory implementations |
| `events.py` | Async `EventBus`; typed domain events |
| `exceptions.py` | Base exception hierarchy for the entire project |

## Rules

- Zero imports from any other N1V2 module.
- All financial values use `Decimal`. No `float` for prices or quantities.
- All datetimes are timezone-aware UTC. Naive datetimes raise `ValueError`.
- `TradingSignal` is a frozen dataclass. It must never be mutated after construction.
