# tests/

## Coverage requirement

**Minimum 85% coverage enforced in CI.** PRs below threshold are blocked.

## Structure

| Directory | Scope |
|-----------|-------|
| `unit/` | Single module in isolation; all I/O mocked |
| `integration/` | Two or more modules together; external services mocked |
| `e2e/` | Full trading cycle (backtest mode); no mocks |

## Critical invariants under test (must never regress)

1. `TradingSignal` idempotency key uniqueness across signals from same strategy+bar
2. Circuit breaker opens after N consecutive failures and recovers after cooling period
3. Risk manager rejects signals exceeding daily drawdown limit
4. Signal deduplication blocks identical signals within the same bar
5. Backtest metrics (Sharpe, drawdown) are deterministic given identical inputs
6. Executor mode assertion halts startup on mismatch
7. `fetch_latest()` never returns an in-progress bar

## Running

```bash
pytest tests/unit/         # fast, no I/O
pytest tests/integration/  # needs Redis (docker-compose up)
pytest tests/e2e/          # runs full backtest cycle
pytest --cov=. --cov-fail-under=85
```
