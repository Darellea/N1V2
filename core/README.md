# core/

**Composition root — wires all 4 layers together.**

The `core` module contains the top-level application orchestrator (`BotEngine`) and the DI factory (`BotFactory`). It is the only module permitted to import from every layer, but it must contain no business logic.

## Allowed Imports

All layers (core is the composition root).

## Key Files

| File | Purpose |
|------|---------|
| `bot_engine.py` | `BotEngine` — initialization sequence, trading cycle loop, graceful shutdown |
| `factory.py` | `BotFactory` — wires the full component graph for a given TradingMode |
| `watchdog.py` | `ComponentWatchdog` — health monitoring and restart orchestration |

## BotEngine

`BotEngine` (1885 lines) is the central orchestrator. It coordinates:

### Initialization Sequence
1. Loads configuration (mode, symbols, timeframes, risk params)
2. Validates config for target mode
3. Sets up data loader, live feed, and caches
4. Loads and validates all enabled strategies
5. Wires risk manager, ML predictor, and executor
6. Registers signal handlers and health registry
7. Starts component watchdog

### Trading Cycle Loop
The `_live_paper_loop()` processes bars through the full pipeline:
- `NewBarEvent` on EventBus → all strategies produce signals
- Signals combined (`SignalCombiner`) and filtered (`MLConfidenceFilter`)
- Each signal evaluated by `RiskManager` → if approved, sized, stopped
- Executor submits order → `ExecutionReport` → `PortfolioTracker` update
- Per-symbol stop-loss/take-profit/trailing-stop evaluation on every bar
- Position exit on stop/tp hit or signal replacement

### Graceful Shutdown
- Drains in-flight orders
- Flush logs and final health snapshot
- Shuts down watchdog, executor, and exchange client
- Emits `BotShutdown` event

### Bar Polling Loop (LIVE/PAPER)
- Polls `fetch_ohlcv()` per symbol at `ws_poll_interval_seconds` (30s default)
- Consecutive failures tracked via `_consecutive_poll_failures` counter
- At `_POLL_FAILURE_THRESHOLD` (3), fires disconnect alert
- Retry exhaustion per symbol caught and isolated (Fix 27) — one symbol's failure does not crash the loop

## BotFactory

`BotFactory.create(mode, config)` wires the full component graph:

```
1. EventBus + HealthRegistry + DIContainer
2. RateLimiter
3. ExchangeClient (BybitClient for LIVE, BinanceClient for PAPER)
4. ML: FeatureEngineer, PredictionCache, RegimeClassifier, SignalFilterModel, MLPredictor
5. Risk: CircuitBreaker, PositionSizer (Kelly/Fixed/Volatility), StopCalculator, RiskManager
6. Data: ParquetDataLoader (BACKTEST/PAPER/OPTIMIZE)
7. Strategies (dynamic import from config.strategy.enabled_strategies)
8. SignalCombiner + MLConfidenceFilter
9. Executor (BacktestExecutor/PaperExecutor/LiveExecutor by mode)
10. PortfolioTracker + ComponentWatchdog
11. BotEngine
```

## Running Modes

BotEngine supports 4 modes, each with different component wiring:

| Mode | Data Source | Executor | Exchange Client |
|------|-------------|----------|-----------------|
| BACKTEST | ParquetDataLoader | BacktestExecutor | None |
| PAPER | ParquetDataLoader (bars via exchange poll → EventBus) | PaperExecutor | BinanceClient (testnet) |
| LIVE | Exchange poll → EventBus | LiveExecutor | BybitClient |
| OPTIMIZE | ParquetDataLoader | BacktestExecutor | None |

## Known Issues

- WFO optimizer has not completed end-to-end successfully (pending Fix 1-25 integration)
- `_consecutive_poll_failures` resets on any symbol success — in multi-symbol scenarios, all symbols must fail to trigger disconnect threshold
- BotEngine imports allow cross-layer visibility at runtime but `import-linter` blocks at import time — test both layers independently
