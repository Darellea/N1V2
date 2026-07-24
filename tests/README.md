# tests/

## Coverage Requirement

**Minimum 85% coverage enforced in CI.** PRs below threshold are blocked. Current coverage: 92.24% (929 passed, 1 skipped).

## Structure

| Directory | Scope | Parallel |
|-----------|-------|----------|
| `unit/` | Single module in isolation; all I/O mocked | Yes (xdist -n 2) |
| `integration/` | Two or more modules together; external services mocked | Yes |
| `e2e/` | Full trading cycle (backtest mode); no mocks | No (`-m e2e`, excluded from default) |

## Running Tests

```bash
pytest tests/                                    # default: unit + integration, parallel
pytest tests/ -m e2e                             # end-to-end tests only
pytest tests/unit/                               # fast, no I/O
pytest tests/integration/                        # needs Redis (docker-compose up)
pytest --cov --cov-fail-under=85 --tb=short -q   # coverage check with short traceback
mypy . --strict                                  # type checking
ruff check .                                     # linting
import-linter .                                  # layer boundary enforcement
```

## Key Test Areas

| Area | Focus | File Pattern |
|------|-------|-------------|
| Backtest correctness | Bar replay, report metrics, determinism | `tests/unit/core/test_backtest_*.py` |
| Position sizing | Kelly vs FixedFractional, edge cases | `tests/unit/risk/test_sizing.py` |
| R-multiple accounting | Win/loss tracking, expectancy | `tests/unit/risk/test_sizing.py` |
| ML pipeline | Feature engineering, inference, caching | `tests/unit/ml/` |
| Risk management | Circuit breaker, exposure checks, exceptions | `tests/unit/risk/` |
| Strategy signals | Signal generation, confidence, dedup | `tests/unit/strategy/` |
| Regression tests | Fix 1-26 validation | `tests/unit/test_regression.py` |
| Strategy confidence | Non-saturation for all 8 strategies | `tests/unit/strategy/` |

## Test Infrastructure

| File | Purpose |
|------|---------|
| `conftest.py` | Session-scoped `config` fixture, `FakeEventBus` |
| `factories.py` | `OHLCVFactory` for deterministic bar sequences |
| `fixtures/` | Shared test fixtures (sample data, mock configs) |
| `benchmark_backtest.py` | Performance timing for full backtest runs |

## Critical Invariants Under Test

Must never regress:
1. `TradingSignal` idempotency key uniqueness across signals from same strategy+bar
2. Circuit breaker opens after N consecutive failures and recovers after cooling period
3. Risk manager rejects signals exceeding daily drawdown limit
4. Signal deduplication blocks identical signals within the same bar
5. Backtest metrics (Sharpe, drawdown) are deterministic given identical inputs
6. Executor mode assertion halts startup on mismatch
7. `fetch_latest()` never returns an in-progress bar
8. All 8 strategies produce `technical_confidence` in range (0, 1) for moderate inputs
9. One symbol's bar-polling failure does not crash other symbols' polling

## Adding Tests

- Unit tests: mirror the module structure in `tests/unit/` (e.g., `tests/unit/risk/test_manager.py`)
- Use `asyncio_mode = auto` — coroutines work without explicit `@pytest.mark.asyncio`
- Use `OHLCVFactory` for deterministic bar sequences
- Use `FakeEventBus` for event-based test scenarios
- Mark e2e tests with `@pytest.mark.e2e` (excluded from default run)
