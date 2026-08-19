# N1V2 — Crypto Algorithmic Trading Framework

Python 3.12+ algorithmic trading framework with a strict 4-layer architecture, async-first event loop, and comprehensive backtesting.

## Architecture

```
infrastructure/ (layer 0 — types, enums, config, DI, events)
  └── data/      (layer 1 — market data, feature store, timeframes)
  │   └── strategy/ (layer 2 — signal generation, regime detection)
  │       └── ml/   (peer layer — feature engineering, model inference)
  │           └── risk/ (layer 3 — position sizing, stops, circuit breakers)
  │               └── execution/ (layer 4 — order lifecycle, exchange adapters)
  └── core/ (composition root — BotEngine orchestrator)
```

Import direction is strictly enforced by `import-linter` in CI. Each layer may only import from layers below it and from `infrastructure/`.

## Project Structure

| Module | Layer | Purpose |
|--------|-------|---------|
| `infrastructure/` | 0 | Types, enums, config, DI container, events, health |
| `data/` | 1 | Historical/live data loading, caching, feature store |
| `strategy/` | 2 | 8 strategy implementations, regime detection, signal combining |
| `ml/` | peer | Feature engineering, model training, regime classification, signal filtering |
| `risk/` | 3 | Position sizing (Kelly/Fixed/Volatility), stops, circuit breakers |
| `execution/` | 4 | Order lifecycle, fill simulation, exchange adapters, idempotency |
| `core/` | — | BotEngine orchestrator, DI factory |
| `backtest/` | — | Bar replay engine, report generation, metrics |
| `optimizer/` | — | Walk-forward optimizer with composite scoring |
| `portfolio/` | — | PortfolioTracker, cash/position/PnL tracking |
| `notifier/` | — | Discord webhook notifications |
| `api/` | — | FastAPI REST server for live monitoring |
| `config/` | — | JSON configuration (default, dev, prod, optimized) |
| `scripts/` | — | Utility scripts (strategy isolation, model training, etc.) |
| `tests/` | — | Unit, integration, and e2e tests |

## Key Technologies

- **Python 3.12+** with `from __future__ import annotations` throughout
- **asyncio** for non-blocking I/O across data, risk, and execution
- **Pydantic v2** for configuration models with strict validation
- **pandas / numpy** for data processing and indicator computation
- **scikit-learn** for ML model training (RandomForest)
- **structlog** for structured logging
- **ccxt** for exchange connectivity
- **FastAPI** for REST API server
- **pytest** with asyncio-mode=auto, xdist parallelization, coverage ≥85%

## Setup

```bash
pip install -e ".[dev]"
cp .env.example .env
# Edit .env with your exchange API keys (for live/paper mode)
```

## Running Modes

```bash
python main.py --mode paper        # Paper trading (default)
python main.py --mode backtest     # Historical bar replay
python main.py --mode live         # Live exchange trading
python main.py --mode optimize     # Hyper-parameter optimization
python main.py --config dev.json   # Override config file
python main.py --mode backtest --start 2023-01-01 --end 2024-01-01
```

## Quick Start (Backtest)

```bash
python main.py --mode backtest
# Output: reports/backtest_<timestamp>.html (full report)
```

## Testing & CI

```bash
pytest tests/                                      # unit + integration (parallel)
pytest tests/ -m e2e                               # end-to-end (excluded from default)
pytest --cov=. --cov-fail-under=85                  # coverage gate
mypy . --strict                                     # type checking
ruff check .                                        # linting
import-linter .                                     # layer boundary enforcement
```

## Non-Negotiable Constraints

| Rule | Enforcement |
|------|------------|
| **Decimal for financial math** | No `float` for price, qty, balance, PnL, fee, percentage |
| **UTC-aware datetimes** | `datetime.now(UTC)` only; never `utcnow()` or naive |
| **bar_timestamp from data** | Must come from OHLCV bar, never wall clock |
| **idempotency_key always set** | SHA-256 of `{strategy_id}\|{symbol}\|{signal_type}\|{bar_timestamp}` |
| **ml_prediction mandatory** | Must be present in `TradingSignal.metadata` |
| **No blocking I/O in async** | Use `asyncio.to_thread()` for sync calls |
| **Frozen dataclasses** | Use `dataclasses.replace()`, never direct assignment |
| **Risk layer never propagates** | Catches all, returns `RiskDecision(approved=False)` |
| **Test coverage ≥85%** | Blocked in CI below threshold |
| **Layer imports enforced** | `import-linter` blocks forbidden cross-layer imports |

## Signal Flow

```
OHLCV bars → DataProvider → EventBus (NewBarEvent)
  → BotEngine dispatches to strategies
    → BaseStrategy.generate_signals() → list[TradingSignal]
      → SignalCombiner (dedup, sort, cap)
        → MLConfidenceFilter (gate by ml_prediction confidence)
          → RiskManager.evaluate() → RiskDecision (approved/rejected)
            → RiskManager.size_position() → position size (Decimal)
              → RiskManager.compute_stops() → StopLevels
                → Executor.submit_order() → ExecutionReport
                  → PortfolioTracker.update() → AccountSnapshot
```

## Known Limitations

- **Determinism** not yet verified on full 2-year range (2022-06-01 to 2024-06-01)
- **DonchianStrategy min_ml_confidence comparison** (0.0 vs 0.40) unresolved
- **WFO optimizer** has not completed end-to-end successfully (pending Fix 1-25 integration)
- **SignalCombiner** confidence-normalization gap: ATRBreakout may dominate Donchian
- **Signal-replacement** fee/slippage asymmetry not addressed
- **Optimizer search space** waste on max_total_exposure_pct
- **Live deployment** sizing uses fixed `portfolio.initial_cash` — revisit compounding behavior before Phase 4
