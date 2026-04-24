# infrastructure/

**Layer 0 — imported by every other module. Imports nothing internal.**

This package is the single source of truth for all shared types, contracts, and
cross-cutting concerns. No business logic lives here.

## Flat files (zero-dependency, imported by all layers)

These files remain at the top level of `infrastructure/` because they have no
internal dependencies and are consumed by every other layer:

| File | Purpose |
|------|---------|
| `enums.py` | `Timeframe`, `TradingMode`, `SignalType`, `SignalStrength` |
| `types.py` | `OHLCV`, `AccountSnapshot`, `ExecutionReport` |
| `signals.py` | `TradingSignal` (frozen), `SignalContext`, `RiskDecision`, `StopLevels` |
| `events.py` | Async `EventBus`; typed domain events |
| `di.py` | Lightweight DI container; singleton and transient registrations |
| `cache.py` | `CacheInterface` + Redis and in-memory implementations |

## Subdirectories

### `config/`
Pydantic v2 settings, env-var loader, defaults, and schema validation.

| File | Purpose |
|------|---------|
| `models.py` | Pydantic settings dataclasses |
| `loader.py` | Env-var and file-based config loading |
| `defaults.py` | Default values for all settings |
| `env_var_schema.py` | Validation schema for `N1V2_*` env vars |

### `exceptions/`
Base exception hierarchy, concrete errors, and error codes for the entire project.

| File | Purpose |
|------|---------|
| `concrete.py` | Concrete exception classes |
| `error_codes.py` | Canonical error-code enum / registry |

### `observability/`
Logging, metrics, distributed tracing, correlation IDs, health checks, and alerting.

| File | Purpose |
|------|---------|
| `logging_config.py` | structlog setup; context var propagation |
| `metrics.py` | Application and business metrics collection |
| `tracing.py` | Distributed trace span management |
| `correlation.py` | Correlation-ID propagation across async boundaries |
| `health.py` | Health-check probes and status aggregation |
| `alerter.py` | Alert routing and throttling |

### `security/`
Credential management, secrets rotation, and access helpers.

| File | Purpose |
|------|---------|
| `credentials.py` | API key / secret handling and rotation |

## Rules

- **Forbidden import rule:** `infrastructure` imports nothing from any other N1V2 module.
- All financial values use `Decimal`. No `float` for prices or quantities.
- All datetimes are timezone-aware UTC. Naive datetimes raise `ValueError`.
- `TradingSignal` is a frozen dataclass. It must never be mutated after construction.
